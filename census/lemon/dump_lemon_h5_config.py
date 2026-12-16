# h5py 直接读 LEMON h5 的 model_config，看清 Keras3 load 失败的病根
import json
import h5py

for fp in [
    r"<EXTERNAL>/LEMON-master\invalid\lenet5-fashion-mnist_origin0.h5",
    r"<EXTERNAL>/LEMON-master\invalid\lenet5-fashion-mnist_origin0-MLA1.h5",
]:
    print("=" * 70)
    print(fp)
    with h5py.File(fp, "r") as f:
        cfg = json.loads(f.attrs["model_config"])
        print("class_name:", cfg["class_name"])
        layers = cfg["config"]["layers"]
        print("layer count:", len(layers))
        for L in layers:
            cls = L["class_name"]
            c = L["config"]
            lname = L.get("name") or c.get("name", "?")
            extra = []
            if cls == "InputLayer":
                extra.append(f"batch_input_shape={c.get('batch_input_shape')}")
            if "kernel_size" in c:
                extra.append(f"kernel_size={c.get('kernel_size')} filters={c.get('filters')} data_format={c.get('data_format')}")
            if "rate" in c:
                extra.append(f"rate={c.get('rate')}")
            print(f"  {lname}: {cls} {' '.join(extra)}")
        # keras_version 与 backend
        print("keras_version:", f.attrs.get("keras_version"), "| backend:", f.attrs.get("backend"))
