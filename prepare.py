"""Local, resumable preparation. Incremental V4 keeps V3 caption and image assets."""
import argparse
from src.index import build, status, build_structured_upgrade, current, INDEX_SCHEMA_V4


def caption_pages(value):
    if value.lower() == 'all':
        return set(range(1, 67))
    pages = set()
    try:
        for item in value.split(','):
            if '-' in item:
                first, last = map(int, item.split('-'))
                if not 1 <= first <= last <= 66:
                    raise ValueError()
                pages.update(range(first, last + 1))
            else:
                pages.add(int(item))
        if not pages or min(pages) < 1 or max(pages) > 66:
            raise ValueError()
    except ValueError as exc:
        raise argparse.ArgumentTypeError('Use 1–66, e.g. 11,16,61-64 or all.') from exc
    return pages


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--mode', choices=['ocr', 'native'], default='ocr')
    ap.add_argument('--enhance', action='store_true', help='Prepare V3 captions if needed; then publish V4.')
    ap.add_argument('--upgrade-v4', action='store_true', help='Incremental structured upgrade ONLY; no caption regeneration.')
    ap.add_argument('--force-structured', action='store_true', help='Rebuild incremental records; reuse caption and spatial OCR checkpoints.')
    ap.add_argument('--refresh-captions', type=caption_pages, metavar='PAGES')
    ap.add_argument('--retry-rejected', action='store_true')
    ap.add_argument('--rebuild', action='store_true', help='Explicit V3 text rebuild followed by V4.')
    ap.add_argument('--download', action='store_true', help='Explicit permission to fetch missing weights.')
    ap.add_argument('--status', action='store_true', help='Inspect status without loading AI models.')
    a = ap.parse_args()
    if a.upgrade_v4 and (a.enhance or a.refresh_captions or a.retry_rejected or a.rebuild or a.download):
        ap.error('--upgrade-v4 cannot be combined with caption preparation or downloads.')
    if a.force_structured and not a.upgrade_v4:
        ap.error('--force-structured requires --upgrade-v4.')
    try:
        if a.status:
            for key, value in status().items():
                print(f'{key}: {value}')
            return
        progress = lambda s: print(s, flush=True)
        if a.upgrade_v4:
            folder = build_structured_upgrade(progress, force=a.force_structured)
        else:
            # When a valid V3/V4 generation already exists, --enhance alone must
            # not rerun the expensive caption pipeline. Explicit refresh/rebuild
            # still remains available for new installations and maintenance.
            try:
                old = current()
                schema = (old/'schema.txt').read_text().strip()
                complete = schema in ('enhanced-v3', INDEX_SCHEMA_V4) and all((old/name).is_file() for name in ('M1.npz','M2.npz','M3.npz','caption_audit.json','mode.txt'))
            except (RuntimeError, OSError):
                complete = False
            if not complete or a.refresh_captions or a.retry_rejected or a.rebuild or a.download:
                build(a.mode, a.rebuild, progress=progress, fetch=a.download,
                      refresh_pages=a.refresh_captions, retry_rejected=a.retry_rejected,
                      upgrade=not complete or a.rebuild)
            folder = build_structured_upgrade(progress)
        print('Active index:', folder, flush=True)
        print('Preparation complete. Previous published generations retained.', flush=True)
    except KeyboardInterrupt:
        ap.exit(130, '\nInterrupted. Completed checkpoints retained; rerun the same command.\n')
    except (OSError, RuntimeError, ValueError) as exc:
        ap.exit(1, f'Preparation stopped: {exc}\nExisting published indexes and checkpoints retained.\n')


if __name__ == '__main__':
    main()
