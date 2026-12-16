import pickle
import re
import numpy as np
import tensorflow

data = pickle.load(open('tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.keras.layers.Attention/5345d4d8941161120d73b812f26abb67c54e13ea.p', 'rb'))

data.pop('causal', None)

while True:
    try:
        tensorflow.keras.layers.Attention(**data)
        break
    except ValueError as e:
        m = re.search(r"Unrecognized keyword arguments passed to \w+: \{(.*)\}", str(e))
        if not m:
            raise
        removed = False
        for key in re.findall(r"'([^']+)':", m.group(1)):
            if key in data:
                data.pop(key)
                removed = True
        if not removed:
            raise