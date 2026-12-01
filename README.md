\# Korean Movie Review Sentiment Classifier



Classifying Korean movie reviews (NSMC dataset) as positive or negative, comparing a classical baseline with a fine-tuned Korean transformer.



\## Results



| Model | Test accuracy | F1 (neg / pos) | Approx. errors on 48,361 reviews |

|---|---|---|---|

| TF-IDF + Logistic Regression | 86.4% | 0.86 / 0.86 | \~6,600 |

| KcBERT (fine-tuned) | \*\*90.5%\*\* | 0.90 / 0.91 | \~4,600 |



The transformer makes about 30% fewer errors than the baseline on the same test set.



\## Data

\- NSMC: \~200k short Naver movie reviews, balanced between positive and negative

\- Cleaned by removing empty rows, duplicates, and test reviews that also appear in train

\- Final sizes: 146,182 train / 48,361 test



\## Models



\*\*Baseline:\*\* character n-grams (1-3) with TF-IDF, 200k features, logistic regression.



\*\*Transformer:\*\* `beomi/kcbert-base` (pretrained on Korean online comments), fine-tuned for 2 epochs on a free Colab T4 GPU (about 17 minutes). Learning rate 2e-5, batch size 32, max length 128. The test set was used only once, for the final evaluation.



\## Error analysis



The baseline mostly failed on sarcasm, idioms made of negative words, missing spaces, slang, emotional characters (ㅠㅠ), and mixed reviews.



On 6 hand-picked reviews the baseline got wrong, the transformer fixed 3 (a rhetorical question, text with no spaces, and a sarcastic review). It still failed on:

\- An idiom meaning "can't find a single flaw"

\- Slang praise with a typo

\- A complaint written with many ㅠㅠ



This is a tiny, hand-picked sample, so it shows behavior and is not a measure of accuracy.



\## Limitations

\- The transformer can be overconfident on mixed reviews: it gave a review with good acting but a disappointing story 0.01 positive, while the baseline stayed near 0.5.

\- NSMC reviews are short (about 35 characters on average), so the model may not work as well on long reviews.

\- Some labels in the dataset are noisy or ambiguous.



\## Files

\- `01\_explore.ipynb`: data exploration, cleaning, and baseline

\- `02\_finetune\_kcbert.ipynb`: KcBERT fine-tuning and evaluation (run on Google Colab)



\## Next

\- Streamlit demo

\## Demo



!\[Demo](screenshots/demo.png)



Run it locally:



1\. Install the requirements: `pip install -r requirements.txt`

2\. Train the model with `02\_finetune\_kcbert.ipynb` (Google Colab, free T4 GPU) and save it to `models/kcbert-nsmc-final/`. The model files are about 435 MB, so they are not stored in this repo.

3\. Start the app: `streamlit run app.py`



The model gets one idiom wrong, "흠을 잡을래야 잡을 수가 없는 스토리" ("a story with no flaws"), predicting negative with 87% confidence:



!\[Failure case](screenshots/demo\_failure.png)

\## Acknowledgements

\- Dataset: \[NSMC](https://github.com/e9t/nsmc) (Naver Sentiment Movie Corpus) by e9t

\- Pretrained model: \[KcBERT](https://huggingface.co/beomi/kcbert-base) by beomi

