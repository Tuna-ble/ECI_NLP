"""Result intake: synthetic snapshots, corrupted bytes, complete five-fold contract."""
import hashlib
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from models.ilif.adapters.merge_labels import evaluate
from models.ilif.adapters.to_predictions import write_jsonl
from models.ilif.scripts.collect_manifest_results import collect_fold
from models.ilif.scripts.durable_checkpoints import publish
from models.ilif.scripts.import_manifest_results import install, write
from models.ilif.tests.test_durable_checkpoints import MemoryStore
from eval.eval import evaluate as contract_evaluate


def fixture(repo, collection):
    manifest = repo / 'data/manifest'
    manifest.mkdir(parents=True)
    documents, pairs = [], []
    for n in range(1, 8):
        documents.append(dict(doc_id='d'+str(n), topic=str(n), sentences=[['Rain', 'causes', 'flood']],
            events=[dict(event_id='e1', sent_id=0, token_start=0, token_end=0, trigger='Rain'),
                    dict(event_id='e2', sent_id=0, token_start=2, token_end=2, trigger='flood')]))
        pairs.append(dict(doc_id='d'+str(n), e1='e1', e2='e2', pair_type='intra', sent_dist=0, label=1))
    write_jsonl(manifest / 'documents.jsonl', documents)
    write_jsonl(manifest / 'pairs.jsonl', pairs)
    folds = [dict(fold=k, test_docs=['d'+str(k)], train_docs=['d'+str(n) for n in range(1,6) if n!=k]) for k in range(1,6)]
    write(manifest / 'splits.json', dict(version='1.0', dataset='ESC v1.5', dev_topics=['6','7'], folds=folds,
                                     llm_subset=dict(fold=1, docs=['d1'], selection_seed=42)))
    mapping = {d['doc_id']: dict(doc_id=d['doc_id'], events=['e1','e2']) for d in documents}
    provenance = dict(event_map_sha256=hashlib.sha256((json.dumps(mapping, ensure_ascii=False, indent=2)+'\n').encode()).hexdigest(),
                      manifest_sha256={name:hashlib.sha256((manifest/name).read_bytes()).hexdigest() for name in ('documents.jsonl','pairs.jsonl','splits.json')})
    write(repo/'runs/evidence/ilif_manifest_preflight/v15_preprocessing.json',dict(provenance=provenance))
    with tempfile.TemporaryDirectory() as tmp:
        for spec in folds:
            fold=spec['fold']; work=Path(tmp) / ('stage'+str(fold));work.mkdir()
            split=dict(train=spec['train_docs'], test=spec['test_docs'], dev=['d6','d7'])
            def raw(doc):
                return dict(doc_id=doc,node1=0,node2=1,gold=1,pred=1,probabilities=[0.2,0.8],
                            pair_type='intra',model='ilif',fold=fold,epoch=1)
            raw_test=[raw(split['test'][0])];raw_dev=[raw(d) for d in split['dev']]
            row=dict(pairs[fold-1]);row.pop('label');row.update(gold=1,pred=1,score=0.8,model='ilif',fold=fold)
            write_jsonl(work/'test_best.jsonl',raw_test);write_jsonl(work/'dev_best.jsonl',raw_dev)
            write_jsonl(work/('fold'+str(fold)+'.jsonl'),[row])
            if fold==1:write_jsonl(work/'llm_subset.jsonl',[row])
            write(work/'split_documents.json',split)
            write(work/'metrics_best.json',dict(epoch=1,dev=evaluate(raw_dev)))
            predictions=work/'predictions/ilif';predictions.mkdir(parents=True)
            write_jsonl(predictions/('fold'+str(fold)+'.jsonl'),[row])
            write(work/'evaluation.json',contract_evaluate(str(predictions),str(manifest),[fold]))
            card=dict(model='ilif',setting='manifest',data='esc_v1.5',fold=fold,seed=209,epochs=30,
                completed_epoch=30,status='completed',best_epoch=1,best_dev_f1=1.0,
                best_checkpoint=str(work/'best_epoch1.pt'),checkpoint=str(work/'last.pt'),log=str(work/'run.log'),
                repo_commit='a'*40, hardware=dict(platform='Kaggle',gpu='test'),
                identity=dict(fold=fold,seed=209,epochs=30,splits=split,provenance=provenance,source_sha256={'worker.py':'hash'}),
                results=dict(test=evaluate(raw_test)))
            write(work/('ilif_fold'+str(fold)+'.yaml'),card)
            (work/'last.pt').write_bytes(b'not unpickled');(work/'best_epoch1.pt').write_bytes(b'not unpickled')
            (work/'run.log').write_text('synthetic training log\n')
            store=MemoryStore();publish(store,work,30)
            collect_fold(store,fold,collection/('fold'+str(fold)))


class ImportTests(unittest.TestCase):
    def test_complete_collection_installs_scores_and_exact_subset(self):
        with tempfile.TemporaryDirectory() as tmp:
            repo, collection=Path(tmp)/'repo',Path(tmp)/'collection'
            fixture(repo,collection)
            with patch('models.ilif.scripts.import_manifest_results.verify_sources'):
                aggregate, records=install(collection,repo)
                # Repeating intake is deterministic and preserves raw evidence.
                second,_=install(collection,repo)
            self.assertEqual(aggregate,second)
            self.assertEqual(aggregate['micro']['all']['tp'],5)
            self.assertEqual(aggregate['n_missing_total'],0)
            self.assertEqual((repo/'predictions/ilif/fold1.jsonl').read_bytes(),(repo/'predictions/ilif/llm_subset.jsonl').read_bytes())
            card=json.loads((repo/'runs/ilif_fold1.yaml').read_text())
            self.assertEqual(card['durable_epoch'],30)
            self.assertTrue(card['checkpoint'].startswith('https://drive.google.com/'))
            self.assertNotIn('last.pt', [p.name for p in (repo/'runs/evidence/ilif_manifest/fold1').iterdir()])

    def test_changed_artifact_is_rejected_before_installing_any_predictions(self):
        with tempfile.TemporaryDirectory() as tmp:
            repo, collection=Path(tmp)/'repo',Path(tmp)/'collection'
            fixture(repo,collection)
            (collection/'fold5/fold5.jsonl').write_text('tampered')
            with patch('models.ilif.scripts.import_manifest_results.verify_sources'):
                with self.assertRaisesRegex(ValueError,'Collected artifact changed'):
                    install(collection,repo)
            self.assertFalse((repo/'predictions').exists())
            self.assertFalse((repo/'runs/ilif_fold1.yaml').exists())

    def test_collection_rejects_corrupted_archive_without_promotion(self):
        with tempfile.TemporaryDirectory() as tmp:
            repo, collection=Path(tmp)/'repo',Path(tmp)/'collection'
            fixture(repo,collection)
            # Reuse a real synthetic receipt but make transport corrupt archive bytes.
            store=MemoryStore()
            with patch.object(store,'receipts',return_value=[dict(id='receipt',appProperties=dict(ilif_epoch='30'))]), \
                 patch('models.ilif.scripts.collect_manifest_results.read_receipt',return_value=json.loads((collection/'fold1/receipt.json').read_text())), \
                 patch.object(store,'download',side_effect=lambda ident,path:path.write_bytes(b'corrupt')):
                with self.assertRaisesRegex(ValueError,'checksum mismatch'):
                    collect_fold(store,1,Path(tmp)/'rejected')
            self.assertFalse((Path(tmp)/'rejected').exists())


if __name__=='__main__':
    unittest.main()
