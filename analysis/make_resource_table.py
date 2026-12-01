"""Validate run cards and render resources using Python 3.7 standard library only.

Accept JSON (a YAML subset) and the mapping/flow/list/block-scalar YAML syntax
used by this repository. Unsupported YAML constructs are rejected, not guessed.
Missing historical measurements stay unknown; draft TODOs are never zeroes.
"""
import argparse
import json
import math
from pathlib import Path
import re
import sys

REQUIRED = ('model', 'setting', 'data', 'upstream_commit', 'repo_commit', 'fold', 'seed',
            'hardware', 'time', 'params', 'peak_vram_gb', 'checkpoint', 'log', 'llm', 'notes')
NESTED = {'hardware': ('gpu', 'ram_gb', 'platform'), 'time': ('train_min', 'infer_min'),
          'params': ('total', 'trainable'), 'llm': ('api_model', 'calls', 'tokens_in', 'tokens_out', 'cost_usd')}


def split_flow(text, delimiter=','):
    parts, start, depth, quote, escape = [], 0, 0, None, False
    for i, char in enumerate(text):
        if escape:
            escape = False
        elif quote and char == '\\' and quote == '"':
            escape = True
        elif char == quote:
            quote = None
        elif not quote:
            if char in ('"', "'"):
                quote = char
            elif char in '{[':
                depth += 1
            elif char in '}]':
                depth -= 1
            elif char == delimiter and depth == 0:
                parts.append(text[start:i].strip())
                start = i + 1
    if quote or depth:
        raise ValueError('Unbalanced YAML flow value')
    return parts + [text[start:].strip()]


def scalar(text):
    text = text.strip()
    if text.startswith('{'):
        if not text.endswith('}'):
            raise ValueError('Invalid flow mapping')
        result = {}
        for item in split_flow(text[1:-1]):
            if not item:
                continue
            key, separator, value = item.partition(':')
            key = key.strip().strip('"\'')
            if not separator or key in result:
                raise ValueError('Invalid/duplicate flow key')
            result[key] = scalar(value)
        return result
    if text.startswith('['):
        if not text.endswith(']'):
            raise ValueError('Invalid flow sequence')
        return [scalar(item) for item in split_flow(text[1:-1]) if item]
    if text.startswith('"'):
        return json.loads(text)
    if text.startswith("'"):
        if not text.endswith("'"):
            raise ValueError('Unterminated YAML string')
        return text[1:-1].replace("''", "'")
    if text.lower() in ('null', '~', ''):
        return None
    if text.lower() in ('true', 'false'):
        return text.lower() == 'true'
    if re.fullmatch(r'[-+]?\d+', text):
        return int(text)
    if re.fullmatch(r'[-+]?(?:\d+\.\d*|\d*\.\d+|\d+)(?:[eE][-+]?\d+)?', text):
        return float(text)
    if text.startswith(('!', '&', '*')):
        raise ValueError('YAML tags/anchors/aliases are unsupported; use JSON')
    return text


def strip_comment(text):
    quote, escape = None, False
    for i, char in enumerate(text):
        if escape:
            escape = False
        elif quote == '"' and char == '\\':
            escape = True
        elif char == quote:
            quote = None
        elif not quote and char in ('"', "'"):
            quote = char
        elif not quote and char == '#' and (i == 0 or text[i - 1].isspace()):
            return text[:i].rstrip()
    return text.rstrip()


def load_card(path):
    text = Path(path).read_text(encoding='utf-8-sig')
    if text.lstrip().startswith('{'):
        def unique(items):
            result = {}
            for key, value in items:
                if key in result:
                    raise ValueError('Duplicate JSON key: ' + key)
                result[key] = value
            return result
        return json.loads(text, object_pairs_hook=unique)
    raw = text.splitlines()
    lines = []
    i = 0
    while i < len(raw):
        line = strip_comment(raw[i])
        i += 1
        if not line.strip():
            continue
        if '\t' in line[:len(line) - len(line.lstrip())]:
            raise ValueError('Tabs in YAML indentation')
        indent = len(line) - len(line.lstrip())
        body = line.strip()
        key, sep, value = body.partition(':')
        if sep and value.strip() in ('|', '|-', '>', '>-'):
            folded = value.strip().startswith('>')
            block = []
            while i < len(raw) and (not raw[i].strip() or len(raw[i]) - len(raw[i].lstrip()) > indent):
                block.append(raw[i].strip())
                i += 1
            body = key + ': ' + json.dumps((' ' if folded else '\n').join(block))
        lines.append((indent, body))
    def parse(index, indent):
        sequence = lines[index][1].startswith('- ')
        container = [] if sequence else {}
        while index < len(lines) and lines[index][0] == indent:
            body = lines[index][1]
            index += 1
            if sequence:
                if not body.startswith('- '):
                    raise ValueError('Mixed YAML sequence/mapping')
                container.append(scalar(body[2:]))
                continue
            key, separator, value = body.partition(':')
            if not separator or key in container:
                raise ValueError('Invalid/duplicate YAML mapping key: ' + key)
            if value.strip():
                container[key] = scalar(value)
            elif index < len(lines) and lines[index][0] > indent:
                container[key], index = parse(index, lines[index][0])
            else:
                container[key] = None
        if index < len(lines) and lines[index][0] > indent:
            raise ValueError('Unsupported YAML nesting; use JSON')
        return container, index
    if not lines:
        raise ValueError('Empty run card')
    result, stop = parse(0, 0)
    if stop != len(lines) or not isinstance(result, dict):
        raise ValueError('Run card must be a top-level mapping')
    return result


def validate(card):
    errors = ['missing ' + name for name in REQUIRED if name not in card]
    for name, fields in NESTED.items():
        value = card.get(name)
        if value is None:
            continue
        if not isinstance(value, dict):
            if name in card:
                errors.append(name + ' must be a mapping')
            continue
        errors.extend('missing {}.{}'.format(name, field) for field in fields if field not in value)
    if card.get('setting') not in ('original', 'manifest'):
        errors.append('setting must be original or manifest')
    for parent, fields in [('time', ['train_min', 'infer_min']), ('params', ['total', 'trainable']),
                           ('hardware', ['ram_gb']), ('llm', ['calls', 'tokens_in', 'tokens_out', 'cost_usd'])]:
        for key in fields:
            value = card.get(parent, {}).get(key) if isinstance(card.get(parent), dict) else None
            if isinstance(value, (int, float)) and (isinstance(value, bool) or not math.isfinite(value) or value < 0):
                errors.append('invalid nonnegative number: {}.{}'.format(parent, key))
    value = card.get('peak_vram_gb')
    if isinstance(value, (int, float)) and (isinstance(value, bool) or not math.isfinite(value) or value < 0):
        errors.append('invalid peak_vram_gb')
    return errors


def render(cards):
    columns = ['Run card', 'Model', 'Setting', 'Data', 'Fold', 'GPU', 'Train h', 'Infer h',
               'Params total', 'Trainable', 'Peak VRAM GiB', 'LLM', 'Calls', 'Tokens in', 'Tokens out', 'USD', 'Validation']
    table = ['| ' + ' | '.join(columns) + ' |', '| ' + ' | '.join(['---'] * len(columns)) + ' |']
    def display(value):
        return 'unknown' if value is None else str(value).replace('|', '\\|').replace('\n', ' ')
    def hours(value):
        return round(value / 60, 4) if type(value) in (int, float) else value
    for path, card, errors in cards:
        def field(parent, key):
            if parent in card and card[parent] is None:
                return 'n/a'
            block = card.get(parent)
            return block.get(key) if isinstance(block, dict) else None
        peak = card.get('peak_vram_gb')
        if type(peak) in (int, float):
            peak = '{:.2f}'.format(peak)
        elif peak is None and 'hardware' in card and card['hardware'] is None:
            peak = 'n/a'
        row = [path.name, card.get('model'), card.get('setting'), card.get('data'), card.get('fold'), field('hardware', 'gpu'),
               hours(field('time', 'train_min')), hours(field('time', 'infer_min')), field('params', 'total'), field('params', 'trainable'),
               peak, field('llm', 'api_model'), field('llm', 'calls'), field('llm', 'tokens_in'), field('llm', 'tokens_out'),
               field('llm', 'cost_usd'), '; '.join(errors) if errors else 'schema OK']
        table.append('| ' + ' | '.join(map(display, row)) + ' |')
    return '\n'.join(table) + '\n\nExplicit null hardware/time/params/llm blocks are n/a; missing fields and null measurements inside a block are unknown. Unknown/TODO values are unmeasured, not zero. Infer time follows each run card; cumulative test time and one-pass latency are not interchangeable. Schema OK checks required fields, not experimental completion.\n'


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--runs', type=Path, default=Path('runs'))
    parser.add_argument('--out', type=Path)
    parser.add_argument('--check', action='store_true')
    args = parser.parse_args()
    cards, failed = [], False
    paths = [p for p in sorted(args.runs.glob('*.yaml')) if p.name != 'TEMPLATE.yaml']
    if not paths:
        print('No run cards found in ' + str(args.runs), file=sys.stderr)
        return 1
    for path in paths:
        try:
            card = load_card(path)
            errors = validate(card)
        except (ValueError, TypeError) as error:
            card = {}
            errors = [str(error)]
        cards.append((path, card, errors))
        for error in errors:
            print('{}: {}'.format(path, error), file=sys.stderr)
        failed |= bool(errors)
    if not args.check:
        result = render(cards)
        if args.out:
            args.out.parent.mkdir(parents=True, exist_ok=True)
            with args.out.open('w', encoding='utf-8', newline='\n') as handle:
                handle.write(result)
        else:
            print(result, end='')
    return int(failed)


if __name__ == '__main__':
    sys.exit(main())
