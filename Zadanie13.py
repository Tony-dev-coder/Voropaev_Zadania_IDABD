letters_spam = 16
letters_not_spam = 13
total_letters = letters_spam + letters_not_spam
words_spam = 101
words_not_spam = 44
V = 10  

dictionary = {
    'unlimited':  {'spam': 2,  'not_spam': 1},
    'million':    {'spam': 4,  'not_spam': 2},
    'online':     {'spam': 0,  'not_spam': 0},
    'offer':      {'spam': 9,  'not_spam': 3},
    'refund':     {'spam': 4,  'not_spam': 7},
    'remove':     {'spam': 9,  'not_spam': 2},
    'investment': {'spam': 29, 'not_spam': 5},
    'membership': {'spam': 27, 'not_spam': 9},
    'bonus':      {'spam': 11, 'not_spam': 5},
    'gift':       {'spam': 6,  'not_spam': 10}
}

email_text = "Access Cash Remove Refund Million Investment Bonus".lower().split()

P_spam = letters_spam / total_letters
P_not_spam = letters_not_spam / total_letters

print(f"Вероятность спама = {P_spam:.3f}")
print(f"Вероятность не спама = {P_not_spam:.3f}")

F_spam = P_spam
F_not_spam = P_not_spam

for word in email_text:
    count_s = dictionary[word]['spam'] if word in dictionary else 0
    count_ns = dictionary[word]['not_spam'] if word in dictionary else 0
    F_spam *= (count_s + 1) / (words_spam + V)
    F_not_spam *= (count_ns + 1) / (words_not_spam + V)
    
print(f"F('спам') = {F_spam:.3f}")
print(f"F('не спам') = {F_not_spam:.3f}")
P_final_spam = F_spam / (F_spam + F_not_spam)
print(f"Итоговая вероятность спама = {P_final_spam:.3f}")
