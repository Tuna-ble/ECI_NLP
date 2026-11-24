"""Discover verified iLIF snapshots across OAuth apps without private properties.

Drive appProperties are private to the writing OAuth app. Legacy Colab files are
identified by the protocol's strict filenames, then the unchanged receipt/archive
verifier checks parent, kind, epoch, server MD5, size and downloaded SHA256.
No remote properties are rewritten. Foreign-client snapshots are never deleted.
"""
import re

from models.ilif.scripts.colab_durable import DriveStore, FIELDS
from models.ilif.scripts.durable_checkpoints import InvalidSnapshot

NAME = re.compile(r'^epoch([0-9]{4})-([0-9a-f]{32})(\.receipt\.json|\.tar)$')


def portable_metadata(metadata, folder_id):
    result = dict(metadata)
    match = NAME.fullmatch(result.get('name', ''))
    if not match or not 1 <= int(match.group(1)) <= 30:
        return result
    if result.get('trashed') or folder_id not in result.get('parents', []):
        raise InvalidSnapshot('Snapshot artifact is outside the selected run folder')
    expected = dict(ilif_kind='receipt' if match.group(3) == '.receipt.json' else 'snapshot',
                    ilif_epoch=str(int(match.group(1))))
    properties = result.get('appProperties') or {}
    if any(key in properties and properties[key] != value for key, value in expected.items()):
        raise InvalidSnapshot('Snapshot name conflicts with visible private properties')
    result['appProperties'] = dict(properties, **expected)
    return result


class CrossClientDriveStore(DriveStore):
    def metadata(self, file_id):
        return portable_metadata(super().metadata(file_id), self.folder_id)

    def receipts(self):
        records, page = [], None
        while True:
            # Deliberately no private appProperties filter. Scope discovery to
            # this exact run folder and validate the entire canonical filename.
            response = self.service.files().list(
                q="'{}' in parents and trashed=false and name contains '.receipt.json'".format(self.folder_id),
                fields='nextPageToken,files({})'.format(FIELDS), pageSize=100,
                pageToken=page).execute(num_retries=3)
            for item in response.get('files', []):
                match = NAME.fullmatch(item.get('name', ''))
                if not match or not 1 <= int(match.group(1)) <= 30 or match.group(3) != '.receipt.json':
                    continue
                try:
                    metadata = portable_metadata(item, self.folder_id)
                except InvalidSnapshot as error:
                    print('Ignoring invalid receipt metadata: ' + str(error), flush=True)
                    continue
                if metadata.get('appProperties', {}).get('ilif_kind') == 'receipt':
                    records.append(metadata)
            page = response.get('nextPageToken')
            if not page:
                return records

    def delete(self, file_id):
        # Pruning may see Colab receipts now. Preserve that historical evidence;
        # only files tagged by the current OAuth app may be deleted by that app.
        raw = super().metadata(file_id)
        if (raw.get('appProperties') or {}).get('ilif_kind') not in ('snapshot', 'receipt', 'probe'):
            portable_metadata(raw, self.folder_id)  # reject wrong folder/trashed
            print('Preserving snapshot from another OAuth client: ' + file_id, flush=True)
            return
        return super().delete(file_id)
