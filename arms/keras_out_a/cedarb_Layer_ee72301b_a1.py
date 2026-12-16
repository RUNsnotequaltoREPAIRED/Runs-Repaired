import pickle
import re
import numpy as np
import tensorflow

data = pickle.load(open('tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.keras.layers.Layer/ee72301b699f81318cd75ddbdac5fa9c1d533d81.p', 'rb'))


def build_layer(kwargs):
    while True:
        try:
            return tensorflow.keras.layers.Layer(**kwargs)
        except ValueError as e:
            match = re.search(r"Unrecognized keyword arguments passed to Layer: \{(.*)\}", str(e))
            if match is None:
                raise
            bad_keys = re.findall(r"'([^']+)'", match.group(1))
            if not bad_keys:
                raise
            for key in bad_keys:
                kwargs.pop(key, None)


build_layer(data)