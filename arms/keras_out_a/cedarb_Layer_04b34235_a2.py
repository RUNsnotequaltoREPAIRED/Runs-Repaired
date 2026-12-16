import ast
import pickle
import re
import numpy as np
import tensorflow

data = pickle.load(open('tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.keras.layers.Layer/04b34235b86790e5646d455bf36dd84bb4d23704.p', 'rb'))

# Remove keyword arguments not supported by the installed Keras version
data.pop('dynamic', None)

layer = None
while True:
    try:
        layer = tensorflow.keras.layers.Layer(**data)
        break
    except ValueError as e:
        match = re.search(r"Unrecognized keyword arguments passed to \w+: (\{.*\})", str(e))
        if match is None:
            raise
        bad_keys = list(ast.literal_eval(match.group(1)).keys())
        if not bad_keys:
            raise
        for key in bad_keys:
            data.pop(key, None)

print(layer)