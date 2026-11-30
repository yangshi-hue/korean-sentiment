# Korean Movie Review Sentiment Classifier

Classifying Korean movie reviews (NSMC dataset) as positive or negative.

Work in progress.

\# Korean Movie Review Sentiment Classifier



Classifying Korean movie reviews (NSMC dataset) as positive or negative.



\## Data

\- NSMC: \~200k short Naver movie reviews, balanced between positive and negative

\- Cleaned by removing empty rows, duplicates, and test reviews that also appear in train

\- Final sizes: 146,182 train / 48,361 test



\## Baseline: TF-IDF + Logistic Regression

\- Character n-grams (1-3), 200k features

\- Test accuracy: \*\*86.4%\*\* (F1 0.86 for both classes)



\## Error analysis (baseline)

The baseline mostly fails on:

\- Sarcasm and rhetorical questions

\- Idioms made of negative words that mean praise

\- Missing spaces, slang, and typos

\- Reviews that mix praise and criticism



\## Next

\- Fine-tune a Korean transformer (KcBERT) and compare

\- Streamlit demo

