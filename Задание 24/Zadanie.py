import warnings
warnings.filterwarnings('ignore')

import numpy as np
import pandas as pd
from gensim.models import KeyedVectors
from scipy.stats import spearmanr

w = KeyedVectors.load_word2vec_format("GoogleNews-vectors-negative300.bin.gz", binary=True)
w_british = KeyedVectors.load_word2vec_format("BN/model.bin", binary=True)


dist_london_england = w.distance("London", "England")
dist_moscow_england = w.distance("Moscow", "England")
print(f"Косинусное расстояние London - England = {dist_london_england:.4f}")
print(f"Косинусное расстояние Moscow - England = {dist_moscow_england:.4f}")

analogy_result = w.most_similar(positive=["England", "Moscow"], negative=["London"], topn=1)
print(f"Результат аналогии = {analogy_result}")

words_list = ["breakfast", "cereal", "dinner", "lunch"]
odd_word = w.doesnt_match(words_list)
print(f"Лишнее слово: {odd_word}")

sentence = "the quick brown fox jumps over the lazy dog"
words = sentence.split()
vectors = [w[word] for word in words if word in w]
sentence_vector = np.mean(vectors, axis=0)
print(f"Размерность полученного вектора предложения = {sentence_vector.shape}")

df = pd.read_csv("wordsim353_sim_rel/wordsim_similarity_goldstandard.txt", sep="\t", header=None)
df.columns = ["first", "second", "score"]

gn_dist, br_dist, scores = [], [], []

for row in df.iterrows():
    w1, w2 = row[1]["first"], row[1]["second"]
    score = row[1]["score"]
    
    w1_br = f"{w1.lower()}_NOUN"
    w2_br = f"{w2.lower()}_NOUN"
    
    try:
        if w1 in w and w2 in w and w1_br in w_british and w2_br in w_british:
            sim_gn = w.similarity(w1, w2)
            sim_br = w_british.similarity(w1_br, w2_br)
            
            gn_dist.append(sim_gn)
            br_dist.append(sim_br)
            scores.append(score)
    except KeyError as e:
        print(e, "Skipping this word.")

corr_gn, _ = spearmanr(gn_dist, scores)
corr_br, _ = spearmanr(br_dist, scores)
print(f"Корреляция Спирмена для модели GN (полная выборка): {corr_gn:.3f}")
print(f"Корреляция Спирмена для модели BR (полная выборка): {corr_br:.3f}")

media_br, bread_br = "media_NOUN", "bread_NOUN"
dist_gn_q1 = w.distance("media", "bread")
dist_br_q1 = w_british.distance(media_br, bread_br)
print(f"1. Результат модели GN = {dist_gn_q1:.3f}")
print(f"   Результат модели BR = {dist_br_q1:.3f}")

q2_words = ["media", "bread", "cucumber", "doctor"]
q2_words_br = [f"{word}_NOUN" for word in q2_words]

odd_gn_q2 = w.doesnt_match(q2_words)
odd_br_q2 = w_british.doesnt_match(q2_words_br).replace("_NOUN", "")
print(f"2. Результат модели GN (лишнее слово): {odd_gn_q2}")
print(f"   Результат модели BR (лишнее слово): {odd_br_q2}")

prov1 = "chain is only as strong as its weakest link"
prov2 = "Actions speak louder than words"

def get_sentence_vec(text, model):
    vectors = [model[word] for word in text.split() if word in model]
    return np.mean(vectors, axis=0)

vec_prov1 = get_sentence_vec(prov1, w)
vec_prov2 = get_sentence_vec(prov2, w)

cos_sim = np.dot(vec_prov1, vec_prov2) / (np.linalg.norm(vec_prov1) * np.linalg.norm(vec_prov2))
dist_proverbs = 1 - cos_sim
print(f"3. Результат модели GN (пословицы): {dist_proverbs:.3f}")

sub_df = df.iloc[14:114]
gn_sub, br_sub, scores_sub = [], [], []
deleted_pairs = 0

for _, row in sub_df.iterrows():
    w1, w2 = row["first"], row["second"]
    score = row["score"]
    w1_br = f"{w1.lower()}_NOUN"
    w2_br = f"{w2.lower()}_NOUN"
    
    if w1 in w and w2 in w and w1_br in w_british and w2_br in w_british:
        gn_sub.append(w.similarity(w1, w2))
        br_sub.append(w_british.similarity(w1_br, w2_br))
        scores_sub.append(score)
    else:
        deleted_pairs += 1

corr_gn_sub, _ = spearmanr(gn_sub, scores_sub)
corr_br_sub, _ = spearmanr(br_sub, scores_sub)

print(f" Коэффциент корреляции спирмена для модели GN = {corr_gn_sub:.3f}")
print(f"   Коэффциент корреляции спирмена для модели BR = {corr_br_sub:.3f}")
print(f"   Количество удаленных из подвыборки пар слов = {deleted_pairs}")

