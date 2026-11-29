## Dataset bias check (simple word model)

### en.csv

- Rows used: 30000
- TF-IDF + Logistic Regression: accuracy **0.9615**, F1 **0.9571**
- Strongest *fake* words: t, s, [video]., ,, us, this, october, –, hillary, 2016, 0, november
- Strongest *real* words: ”, said, said., on, —, a, u.s., trump’s, president, --, minister, in

### te.csv

- Rows used: 10000
- TF-IDF + Logistic Regression: accuracy **0.8710**, F1 **0.8748**
- Strongest *fake* words: ట్రంప్, (వీడియో), [వీడియో], 2016, హిల్లరీ, ఒబామా, (వీడియో)., మీరు, అక్టోబర్, నాశనం, 0, కేవలం
- Strongest *real* words: చెప్పారు., అన్నారు., మంగళవారం, అధ్యక్షుడు, శుక్రవారం, గురువారం, బుధవారం, యు., మిస్టర్, సోమవారం, ఎస్., తెలిపింది.
