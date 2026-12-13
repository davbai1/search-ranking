import pandas as pd
import polars as pl
from catboost import CatBoostClassifier, CatBoostRanker, sum_models

from features import KEY, SEARCH, ROOT, build_features, context_bonus, read_split
from pack_submission import align_predictions, pack_submission


def fit(df, x):
    y, groups = df['target'], df[SEARCH].rle_id()
    opts = dict(l2_leaf_reg=4, thread_count=4, verbose=False, allow_writing_files=False)
    rank = dict(loss_function='YetiRank:permutations=3', **opts)
    # Первые три параметра — число деревьев, шаг и глубина.
    deep = CatBoostRanker(200, .12, 6, random_seed=27, **rank)
    shallow = CatBoostRanker(220, .14, 5, random_seed=35, bootstrap_type='No', random_strength=.05, **rank)
    action = CatBoostClassifier(240, .12, 5, random_seed=32, border_count=48, random_strength=.3, **opts)
    rankers = [m.fit(x, y, group_id=groups) for m in (deep, shallow)]
    return sum_models([*rankers, action.fit(x, y > 0)], weights=[1 / 3] * 3)


def dcg(key):
    ranked = pl.col('target').sort_by([key, 'item_id'], descending=[True, False])
    return (ranked / pl.int_range(2, pl.len() + 2).log(2)).head(10).sum()


def main():
    train = read_split('train').filter(pl.col('target').max().over(SEARCH) > 0)
    x, folds = build_features(train), []
    # Оставляем сутки на формирование метки.
    for day in (3, 4):
        past, now = train['day'] <= day - 2, train['day'] == day
        model = fit(train.filter(past), x.filter(past))
        folds.append(train.filter(now).with_columns(raw=model.predict(x.filter(now))))

    model = fit(train, x)
    model.save_model(ROOT / 'ranker.cbm')
    test = read_split('test')
    test = test.with_columns(raw=model.predict(build_features(test)))
    valid, test = (d.with_columns(score=d['raw'] + context_bonus(d)) for d in (pl.concat(folds), test))

    metric = valid.group_by('day', SEARCH).agg(ndcg=dcg('score') / dcg('target')).drop(SEARCH)
    print(f'NDCG@10 = {metric["ndcg"].mean():.8f}', metric.group_by('day').mean().sort('day'), sep='\n')

    template = pd.read_csv(ROOT / 'sample_submission.csv', usecols=KEY, dtype=str)
    predictions = pd.DataFrame(test.select(*KEY, 'score').to_dict(as_series=False))
    answers = align_predictions(template, predictions)
    answers.to_csv(ROOT / 'submission.csv', index=False)
    (ROOT / 'submission-top10.txt').write_text(pack_submission(answers), encoding='ascii')


if __name__ == '__main__':
    main()
