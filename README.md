Solomon's Seal — machine learning on courier delivery data

Part of the Solomon's Seal project at the Concordia University Wisconsin AI & Quantum Lab, which is working toward running machine learning on encrypted data using fully homomorphic encryption. Everything in this repository runs on plaintext data. No encryption is involved yet.

The question here is narrower: can a small language model predict delivery times better than ordinary machine learning on the same data?

The data

data/fake_deliveries.csv holds 10,000 synthetic courier deliveries. Each row records the distance, parcel weight, zone, vehicle, weather, traffic and so on, plus how many minutes the delivery took.

The data is generated, not real, so nothing in it is sensitive.

Three columns are dropped before any model sees them:

Column	Why
delivery_id	Only a label
drive_minutes	Adds up to the answer with the next one
dwell_minutes	Same — both are unknown before the courier sets off

That leaves 12 inputs and 1 answer. The 9 numeric columns are kept as they are, except distance and weight which are log-transformed, and the 3 text columns become 9 yes/no columns. So 18 features in total.

The experiments

slm/slm_model.py runs three, all using MiniLM (all-MiniLM-L6-v2, 22.7M parameters).

Each delivery is also written out as an English sentence:

City delivery by bike in rain. Distance 4.96 km, parcel 2.21 kg, 4 pm, rush hour, not a holiday, no parcel locker, 13 stops on the route, traffic index 2.12, driver has 7.6 years of experience.

Step	Input to the model	What is trained
A	The 384 numbers MiniLM produces from the sentence	Ridge only
B	Those 384 plus the 18 features, so 402	Ridge only
C	The sentence, with MiniLM fine-tuned on it	MiniLM and an output layer

In A and B, MiniLM is frozen: it turns text into numbers and learns nothing about deliveries. In C it is trained further.

Results

Scored on the same 2,000 held-out deliveries in every case.

Model	Test R²	Average error
Linear regression on the 18 features	0.707	—
Decision tree	0.613	—
Step A: MiniLM embeddings only	0.625	8.66 min
Step B: embeddings + 18 features	0.708	7.59 min
Step C: fine-tuned MiniLM, seed 0	0.663	8.30 min

None of the language-model approaches beat plain linear regression. Step B's 0.708 against the baseline's 0.707 is a difference of 0.001, while changing the train/test split seed alone moves the score by about 0.017 — so that gap is noise, not an improvement.

This is a reasonable outcome rather than a failure. The sentence contains no information the 18 columns do not already hold, so there was nothing extra for MiniLM to find.

Running it

Python 3.12 is expected. Install the dependencies:

bash
pip install numpy pandas scikit-learn torch sentence-transformers transformers

Then, from the repository root:

bash
python3 slm/slm_model.py --step sentences   # print five example sentences and stop
python3 slm/slm_model.py --step A           # embeddings + ridge
python3 slm/slm_model.py --step B           # embeddings + 18 features + ridge
python3 slm/slm_model.py --step C --seed 0  # fine-tune MiniLM

Options:

Flag	Meaning	Default
--step	Which experiment: sentences, A, B or C. Required	—
--seed	Training randomness, step C only	0
--epochs	Passes over the training data, step C only	3
--quick	A one-minute run of step C to check it works	off

Steps A and B finish in seconds once the embeddings are cached. Step C takes considerably longer, since it trains the whole model.

Scores are appended to slm/results/slm_<date>.csv. The first run writes the embeddings to slm/cache/, and later runs reuse them.

How the data is split

Fixed by SPLIT_SEED = 0, so every model is judged on the same rows.

Set	Rows	Used for
Fit	6,400	Training while comparing the six alpha values
Validation	1,600	Choosing alpha
Test	2,000	The final score, read once
Layout
data/
  fake_deliveries.csv      10,000 synthetic deliveries
slm/
  slm_model.py             steps A, B and C
  cache/                   saved embeddings (not tracked)
  results/                 scores, one row per run
decision_tree/
random_forest/
xgboost/
Still to do
Run step C with seeds 1 and 2, to see whether 0.663 holds up
Step A's alpha grid starts at 0.01, but 0.0001 scored better on the validation set; worth extending the list
hour is treated as a plain number, so 23 and 1 look far apart when they are an hour apart. Encoding it as sine and cosine would fix that, though its weight is small enough that it probably changes little