import pickle
import numpy as np
import tensorflow

data = pickle.load(open('./tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.keras.layers.Attention/4319e0f8e72c6eff162777987b47199efbbc40dd.p', 'rb'))

accepted = {}
for key, value in data.items():
    trial = dict(accepted)
    trial[key] = value
    try:
        tensorflow.keras.layers.Attention(**trial)
        accepted = trial
    except Exception:
        continue

tensorflow.keras.layers.Attention(**accepted)