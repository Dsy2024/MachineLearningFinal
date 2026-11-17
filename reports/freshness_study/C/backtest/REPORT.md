# Conservative walk-forward research

All 3 outer folds and 50 target stocks are included. Models train on Top100, using only labels passing availability cutoff. Hyperparameters use an earlier 60-day inner split. Daily/cumulative scores follow the official linear return objective. The inner_selected policy chooses the deployable recipe using only inner data. Outer leaderboard winners are descriptive.

         model     score  mean_daily_score  cumulative_score  accuracy  daily_std  daily_median  positive_day_ratio  worst_day  days  rows    ci_low  ci_high  auc
       elastic  0.000745          0.000745          0.509074  0.545212   0.007728      0.000160            0.512445  -0.037742   683 34150  0.000141 0.001252 None
      ensemble  0.000740          0.000740          0.505386  0.541786   0.007613      0.000481            0.521230  -0.038438   683 34150  0.000187 0.001224 None
         ridge  0.000656          0.000656          0.447832  0.538331   0.007468      0.000385            0.530015  -0.036564   683 34150  0.000098 0.001123 None
inner_selected  0.000608          0.000608          0.415268  0.540820   0.007721      0.000171            0.509517  -0.033157   683 34150 -0.000001 0.001099 None
 lgb_regressor  0.000605          0.000605          0.413252  0.530630   0.007913      0.000313            0.513909  -0.038438   683 34150  0.000021 0.001066 None
   always_down  0.000496          0.000496          0.339093  0.554788   0.008601      0.000116            0.509517  -0.051099   683 34150 -0.000130 0.000991 None
     always_up -0.000496         -0.000496         -0.339093  0.445212   0.008601     -0.000116            0.490483  -0.045772   683 34150 -0.000991 0.000130 None

95% confidence intervals use moving blocks of 5 trading dates. Paired excess CIs compare always-down on identical dates. Historical publication times and adjusted-price vintages are absent; delays are assumptions, not proof of historical availability. Earlier work inspected these periods, so this report cannot establish independent future superiority. A positive average alone does not prove a stable edge. External data is disabled.
