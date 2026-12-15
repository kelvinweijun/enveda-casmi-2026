"""Read only the sanitized score export. No Kaggle connection or scientific packages required."""
import csv
from pathlib import Path
from decimal import Decimal

RESULTS = Path(__file__).resolve().parents[1] / 'results'


def read_scores():
    with (RESULTS / 'submissions.csv').open(encoding='utf-8', newline='') as file:
        rows = list(csv.DictReader(file))
    if len(set(row['ref'] for row in rows)) != len(rows):
        raise ValueError('Duplicate submission identifiers')
    return [row for row in rows if row['status'] == 'COMPLETE' and row['public'] and row['private']]


def summarize(rows):
    high = max(Decimal(row['public']) for row in rows)
    tied = [row for row in rows if Decimal(row['public']) == high]
    best = max(rows, key=lambda row: Decimal(row['private']))
    print(f'{len(rows)} entries have both scores.')
    print(f'{len(tied)} entries tied at the displayed public maximum of {high}.')
    for row in tied:
        print(f"  {row['ref']} scored {row['private']} privately.")
    print(f"Highest observed individual private score was {best['private']} on entry {best['ref']}.")
    print('The private leaderboard gives the official team standing separately.')


if __name__ == '__main__':
    summarize(read_scores())
