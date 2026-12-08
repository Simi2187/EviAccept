"""Break down EviAccept's runtime saving relative to the full-key cache by change class.

Usage: python runtime_by_change_class.py refit_validators/runs.csv
Averages each episode over the repetitions in runs.csv and reports, per change class,
the summed saving (seconds) and the number of episodes on which each strategy was faster.
"""
import csv, collections, statistics, sys

TIE = 0.05  # seconds; smaller differences are reported as ties

def main(path, base='B4*+A', ours='M'):
    times, classes = collections.defaultdict(dict), {}
    with open(path, newline='') as f:
        for row in csv.DictReader(f):
            times[(row['rep'], row['episode_id'])][row['method']] = float(row['seconds'])
            classes[row['episode_id']] = row['change_class']
    per_episode = collections.defaultdict(list)
    for (rep, episode), t in times.items():
        if base in t and ours in t:
            per_episode[episode].append(t[base] - t[ours])
    saving = {e: sum(d) / len(d) for e, d in per_episode.items()}
    by_class = collections.defaultdict(list)
    for e, d in saving.items():
        by_class[classes[e]].append(d)
    print(f'total saving per repetition: {sum(saving.values()):.1f} s over {len(saving)} episodes')
    print(f'{"change class":30s} {"n":>4s} {"saving_s":>9s} {"ours_faster":>12s} {"base_faster":>12s}')
    for c, d in sorted(by_class.items(), key=lambda kv: -sum(kv[1])):
        print(f'{c:30s} {len(d):4d} {sum(d):9.1f} {sum(x > TIE for x in d):12d} {sum(x < -TIE for x in d):12d}')
    losses = [-d for d in saving.values() if d < -TIE]
    print(f'{base} faster on {len(losses)} episodes (median {statistics.median(losses):.2f} s); '
          f'{ours} faster on {sum(d > TIE for d in saving.values())}; '
          f'ties {sum(abs(d) <= TIE for d in saving.values())}')

if __name__ == '__main__':
    main(sys.argv[1])
