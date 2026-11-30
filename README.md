# Water end-use disaggregation

I have once worked on the water utility function decompositioning in one of my startup. Initially, I thought the problem is the simple time series decomposition, taking seasonality and trend while in reality, the method is non trivial information extraction, using the state transition(Hidden Markov). At 2021, there was not the single solution to be applied to this problem and this repository demonstrates the powerful machine learning models to showcase the problem using the open source data source. 

Splits a household's total water-meter flow into end-use categories (shower, toilet, kitchen, washbasin, bidet, laundry), using real labelled data from the [WEUSEDTO dataset](https://github.com/AnnaDiMauro/WEUSEDTO-Data) (CC BY 4.0).

`water_disaggregation.ipynb` walks through the analysis. The code is in the `waterdisagg` package:

| Module | What it does |
|---|---|
| `data.py` | download WEUSEDTO, build the 10 s aggregate and the ground truth |
| `events.py` | cut the flow into usage events, compute features, allocate volume |
| `templates.py` | find and remove fixed-pattern fixtures (toilet refill, dishwasher) |
| `models.py` | hour-of-day baseline, event classifier, `FactorialHMM` and `EventSequenceHMM` (built on `hmmlearn`) |
| `layers.py` | split overlapping uses inside an event into additive layers, from flow steps |
| `neural.py` | convolutional source-separation network trained with synthetic mixing (PyTorch) |
| `evaluation.py` | Estimation Accuracy, comparison table, paired day bootstrap, plotting helpers |

Results on the held-out year (2020): templates + gradient-boosted classifier reach Estimation Accuracy 0.81, with every category's share within ~3 percentage points. Layer splitting at flow steps and a neural source-separation network trained on synthetic mixtures handle overlapping uses better, but lose more on clean events, and a paired day bootstrap shows no method beats it. A learning curve suggests more labelled data would help most.

```bash
python3 -m venv .venv && .venv/bin/pip install -r requirements.txt
.venv/bin/jupyter lab water_disaggregation.ipynb   # data downloads on first run
```
