import re
from pathlib import Path

import numpy as np
import polars as pl
from rapidfuzz import fuzz

ROOT, SEARCH, AGE = Path(__file__).resolve().parent, 'search_id', 'item_age_days'
KEY = [SEARCH, 'item_id']
HISTORY = ['day', 'item_id', 'user_views_7d']  # Счётчик может совпасть у разных людей
SIM = 'token_set_ratio token_sort_ratio partial_ratio cover prec'.split()
TEXT = SIM + 'qlen tlen words prefix both_num miss_num extra_num'.split()
price, age, pctr, gap, prefix = map(pl.col, ['price', AGE, 'pctr', 'price_vs_user_logcat_median_7d', 'prefix'])


def read_split(name):
    df = pl.read_csv(ROOT / f'{name}.csv.gz', infer_schema_length=10_000).sort(KEY)
    prior = age.rank('min') - 1
    return df.with_columns(
        prior=prior.over(HISTORY),  # Более ранние показы за день
        prior_query=prior.over(*HISTORY, 'query'),  # Из них по тому же запросу
    )


def word_match(q, t):
    qw, tw = q.split(), t.split()
    scores = [[fuzz.ratio(w, other) for other in tw] for w in qw] if qw and tw else [[0]]
    q4, t4 = ({w[:4] for w in words} for words in (qw, tw))
    qn, tn = ({w for w in words if w.isdigit()} for words in (qw, tw))
    return (
        fuzz.token_set_ratio(q, t),  # token_set_ratio - сходство наборов слов
        fuzz.token_sort_ratio(q, t),  # token_sort_ratio - сходство после сортировки слов
        fuzz.partial_ratio(q, t),  # partial_ratio - лучшее совпадение с фрагментом
        sum(map(max, scores)) / len(scores),  # cover - покрытие слов запроса заголовком
        sum(map(max, zip(*scores))) / len(scores[0]),  # prec - покрытие слов заголовка запросом
        len(q),  # qlen - символов в запросе
        len(t),  # tlen - символов в заголовке
        max(1, len(set(tw))),  # words - разных слов в заголовке, минимум одно
        len(q4 & t4) / max(1, len(q4 | t4)),  # prefix - доля общих префиксов до 4 символов
        len(qn & tn),  # both_num - общие числа
        len(qn - tn),  # miss_num - числа только в запросе
        len(tn - qn),  # extra_num - числа только в заголовке
    )


def build_features(df):
    query, title = df.select(pl.col('query', 'title').fill_null('').str.to_lowercase().str.replace_all('ё', 'е')
        .str.replace_all('[скрыто]', ' ', literal=True).str.extract_all('[а-яa-z]+|[0-9]+').list.join(' '))
    text = pl.DataFrame(map(word_match, query, title), schema=TEXT, orient='row').cast(pl.Float32)

    def distance(mask):
        return (price.log1p() - price.log1p().filter(mask).median().over(SEARCH)).abs()  # Расстояние до медианы лог-цен

    return df.hstack(text).select(
        price,  # Цена объявления
        pctr,  # Исходная вероятность открытия
        age,  # item_age_days - возраст объявления в днях
        'category',  # Категория выдачи
        'user_views_7d',  # Все просмотры за неделю
        'user_item_views_7d',  # Просмотры объявления за неделю
        'user_logcat_views_7d',  # Просмотры в категории за неделю
        'user_item_hours_since_view',  # Часов после просмотра объявления
        'user_logcat_view_share_7d',  # Доля категории в просмотрах
        'user_logcat_hours_since_view',  # Часов после просмотра в категории
        'user_logcat_median_view_price_7d',  # Медианная цена просмотренных товаров категории
        gap,  # price_vs_user_logcat_median_7d - логарифм отношения цены к этой медиане
        'prior', 'prior_query', *TEXT[:8],

        price.rank().over(SEARCH).alias('price_rank'),  # От дешёвых к дорогим
        pctr.rank().over(SEARCH).alias('pctr_rank'),  # От низкого pctr к высокому
        age.rank().over(SEARCH).alias('item_age_days_rank'),  # От новых к старым
        pl.col(SIM).rank().over(SEARCH).name.suffix('_rank'),  # Ранг каждого сходства по возрастанию
        (pl.col(SIM) - pl.col(SIM).mean().over(SEARCH)).name.suffix('_diff'),  # Сходство минус среднее по выдаче

        n=pl.len().over(SEARCH),  # Размер выдачи
        similar=pl.len().over(SEARCH, 'title'),  # Объявлений с тем же заголовком
        prior_mean=pl.mean('prior').over(SEARCH),  # Среднее число прошлых показов
        price_dist=gap.abs(),  # Отклонение от привычной цены без знака
        p_mean=pctr.mean().over(SEARCH),  # Средний pctr в выдаче
        p_diff=pctr - pctr.mean().over(SEARCH),  # Отклонение pctr от среднего
        price_rel=price.log1p() - price.median().over(SEARCH).log1p(),  # Отклонение лог-цены от медианной
        age_rel=age.log() - age.median().over(SEARCH).log(),  # Логарифм отношения возраста к медиане
        prefix=prefix,  # Доля общих префиксов
        prefix_rank=(-prefix).rank().over(SEARCH),  # Ранг prefix по убыванию
        prefix_delta=prefix - prefix.mean().over(SEARCH),  # Отклонение prefix от среднего
        both_num=pl.col('both_num'), miss_num=pl.col('miss_num'), extra_num=pl.col('extra_num'),

        top_cost=distance(pctr.rank(descending=True) <= 5),  # Цена относительно топ-5 по pctr
        match_cost=distance(pl.col('cover') == pl.max('cover')),  # Цена относительно лидеров по cover
        viewed_cost=distance((pl.col('user_item_views_7d') > 0) & (price > 0)),  # Цена относительно просмотренных
    ).cast(pl.Float32)


def context_bonus(df):
    """Поправка к прогнозу для выдач, сгруппированных по search_id."""
    def terms(text):
        return {s[:3] for s in re.findall('[а-яa-z]{2,}|[0-9]+', (text or '').lower().replace('ё', 'е'))}

    def standard(x, eps=.01, limits=(-2.5, 2.5)):
        return ((x - x.mean()) / (x.std() + eps)).clip(*limits)

    groups = df.group_by(SEARCH, maintain_order=True).agg(pl.col('query').first(), 'title', 'price', 'pctr')
    bonus = []
    for _, query, titles, prices, ctr in groups.iter_rows():
        requested, words = terms(query), list(map(terms, titles))
        vocab = sorted(requested.union(*words))
        hit = np.array([[s in title for s in vocab] for title in words], dtype=float)  # Префиксы в заголовках
        idf = np.log((len(words) + .5) / (hit.sum(0) + .5))  # Редкость префикса в выдаче
        weights = (idf + .15) * np.array([s in requested for s in vocab])
        coverage = hit @ weights / (weights.sum() + .001)  # Покрытие запроса с учётом редкости

        x, cost = hit * (idf + .5), np.log1p(prices)
        x /= np.linalg.norm(x, axis=1, keepdims=True).clip(.001)
        sim = (x @ x.T) * np.exp(-np.abs(cost[:, None] - cost))  # Сходство заголовков и цен
        np.fill_diagonal(sim, 0)  # Исключаем само объявление
        support = sim @ standard(np.array(ctr), 1e-5, (-3, 4)) / np.sqrt(sim.sum(1) + .01)  # Вклад pctr соседей
        bonus.append(.09 * standard(support) + .06 * standard(coverage))

    nearest = pl.min_horizontal(age.diff(k).abs().over(SEARCH, order_by=AGE) for k in (1, -1))  # Разница возрастов
    penalty = .35 * (nearest < .002).fill_null(False) + .15 * pl.col('prior_query').log1p()  # Штраф за повторы и близкий возраст
    return np.concatenate(bonus) - df.select(penalty).to_series().to_numpy()
