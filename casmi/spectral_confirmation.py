"""Compare a deep contender with the first two guesses using measured spectra."""
from .deep_ranking import place_deep


MODELS = ('ridge', 'forward', 'direct')
MINIMUM_GAP = .025


def score_agreement(anchor, proposals, query, models, with_control=False):
    if tuple(name for name, _, _ in models) != MODELS:
        raise ValueError('Expected the ridge, forward, and direct models in order')
    compared = {m: [anchor[m][0], anchor[m][1], anchor[m][rank - 1]]
                for m, rank in proposals[['molecule_id', 'rank']].itertuples(index=False, name=None)}
    gaps = proposals.set_index('molecule_id')[['rank', 'probability']].copy()
    channels = ('analogue', 'control') if with_control else ('analogue',)
    for model, scorer, artifact in models:
        if not compared:
            for channel in channels:
                gaps[f'{model}_{channel}_head'] = []
                gaps[f'{model}_{channel}_second'] = []
            continue
        scores = scorer(compared, query, artifact, with_control=with_control)
        if len(scores) != 3 * len(compared) or set(scores.molecule_id) != set(compared):
            raise ValueError('The spectral models returned an incomplete comparison')
        for channel in channels:
            values = scores.pivot(index='molecule_id', columns='rank', values=channel)
            gaps[f'{model}_{channel}_head'] = values[3] - values[1]
            gaps[f'{model}_{channel}_second'] = values[3] - values[2]
    return gaps


def supported(gaps, channel, competitor):
    columns = [f'{name}_{channel}_{competitor}' for name in MODELS]
    return set(gaps.index[gaps[columns].ge(MINIMUM_GAP).sum(axis=1).ge(2)])


def approved(proposals, gaps, channel='analogue', allow_uncorroborated=True):
    selected = set(proposals.molecule_id)
    if allow_uncorroborated:
        selected = set(proposals.loc[proposals.corroborated, 'molecule_id']) | supported(gaps, channel, 'second')
    heads = selected & supported(gaps, channel, 'head')
    return selected, heads


def apply_positions(anchor, proposals, selected, heads):
    keep = proposals.loc[proposals.molecule_id.isin(selected)]
    to_second = keep.loc[~keep.molecule_id.isin(heads)]
    to_first = keep.loc[keep.molecule_id.isin(heads)]
    return place_deep(place_deep(anchor, to_second, position=2), to_first, position=1)
