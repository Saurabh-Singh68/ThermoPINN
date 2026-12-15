from thermopinn.data import generate_dataset

def test_dataset_split_is_trajectory_level(tmp_path):
    cfg={"seed":2,"physics":{"nx":5,"ny":5,"duration_s":1.,"dt_s":.5,"source_w_m3":10.},
         "data":{"sensor_count":3,"observation_times":2,"train_conditions":2,"validation_conditions":1,"test_conditions":1}}
    p=generate_dataset(cfg,tmp_path/"d.npz")
    import numpy as np
    with np.load(p) as d:
        assert len(d["condition_split"])==4
        assert set(d["condition_split"].astype(str))=={"train","validation","test"}
