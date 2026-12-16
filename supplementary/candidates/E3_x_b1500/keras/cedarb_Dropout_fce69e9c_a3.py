import pickle
import numpy as np
import tensorflow

data = pickle.load(open('./tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.keras.layers.Dropout/fce69e9c0c3a4d920c08bccb2709315e39c7403b.p', 'rb'))

# Sanitize the 'rate' argument so it is a valid finite float between 0 and 1
rate = data.get('rate', 0.5)
try:
    rate = float(rate)
except (TypeError, ValueError):
    rate = 0.5
if not np.isfinite(rate):
    rate = 0.5
rate = min(max(rate, 0.0), 1.0)
data['rate'] = rate

tensorflow.keras.layers.Dropout(**data)