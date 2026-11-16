# Sources and methodological references

The data actually used are local teacher-provided `final.pdf`, `fin_pred_data/data/info.json`, both `market/` directories, both `global/global_data.csv` files, and `sample_submission.csv`. SHA-256 hashes and raw bytes are retained. No external market observations were downloaded or fabricated. Local PDF text is in `official_rules.txt`.

Primary implementation references:

- scikit-learn, [TimeSeriesSplit](https://scikit-learn.org/stable/modules/generated/sklearn.model_selection.TimeSeriesSplit): time order motivates grouping all stocks by date. This project implements its own explicit dated folds and release delay rather than applying a row-level splitter.
- XGBoost, [installation guide](https://xgboost.readthedocs.io/en/stable/install.html): official CPU package selected because the pipeline trains on CPU.
- LightGBM, [Booster.predict](https://lightgbm.readthedocs.io/en/latest/pythonapi/lightgbm.Booster.html): native `pred_contrib=True` provides feature contributions with an additional expected-value column; the report removes that final intercept column before averaging absolute contributions.
- CatBoost, [documentation](https://catboost.ai/docs/).
- Optuna, [documentation](https://optuna.readthedocs.io/).

No quoted source passages or claimed external dataset results are included. Documentation links are references, not evidence for model predictive performance. Only saved predictions and true teacher returns support the experimental tables.

Original model papers for the survey bibliography:

- Breiman, L. (2001). [Random Forests](https://doi.org/10.1023/A:1010933404324). *Machine Learning*, 45, 5–32.
- Chen, T. & Guestrin, C. (2016). [XGBoost: A Scalable Tree Boosting System](https://arxiv.org/abs/1603.02754).
- Ke, G. et al. (2017). [LightGBM: A Highly Efficient Gradient Boosting Decision Tree](https://proceedings.neurips.cc/paper/2017/hash/6449f44a102fde848669bdd9eb6b76fa-Abstract.html). NIPS 2017.
- Prokhorenkova, L. et al. (2018). [CatBoost: unbiased boosting with categorical features](https://proceedings.neurips.cc/paper_files/paper/2018/hash/14491b756b3a51daac41c24863285549-Abstract.html). NeurIPS 2018.

CatBoost is used here with the same training-fitted stock one-hot representation as other models. The implementation does not claim to test its native categorical target-statistics advantages separately.

- Geurts, P., Ernst, D. & Wehenkel, L. (2006). [Extremely randomized trees](https://doi.org/10.1007/s10994-006-6226-1). *Machine Learning*, 63, 3–42.
