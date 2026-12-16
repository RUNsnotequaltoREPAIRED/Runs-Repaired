import pickle
import numpy as np
import tensorflow

data = pickle.load(open('./tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.keras.layers.AlphaDropout/a69f8ff566ee46c556d8a790dc86539f92be28bb.p', 'rb'))

# Sanitize kwargs: collapse single-element / scalar-like arrays to Python scalars
cleaned = {}
for k, v in data.items():
    if isinstance(v, np.ndarray):
        if v.size == 1:
            v = v.item()
        else:
            v = v.tolist()
    if k == 'rate' and not isinstance(v, (int, float)):
        try:
            v = float(v)
        except Exception:
            v = 0.5
    cleaned[k] = v

tensorflow.keras.layers.AlphaDropout(**cleaned)