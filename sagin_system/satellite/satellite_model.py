import numpy as np
import random
import pickle



def load_data(file_in):
    if file_in.endswith(".npy"):
        return np.load(file_in, allow_pickle=True).item()
    elif file_in.endswidth(".pkl"):
        with open(file_in, "rb") as f:
            return pickle.load(f)
    else :
        raise ValueError("Check File, it should be ended with .npy or .pkl")



def get_random_300(data, n_steps=300, max_trials=1000, reindex=True):
    """
    Return a dict with the number of keys is equal the n_steps parameter. Moreover, the 'value'
    of a starting key is random from 0 to 86399 - n_steps. 
    The 'value' of the following keys is increment by 1, which are known as the following time step after the starting step
    """
    all_steps = data.keys()
    min_step, max_step = min(all_steps), max(all_steps)

    # random.seed(1)

    for _ in range(max_trials):
        start_step = random.randint(min_step, max_step -n_steps)
        segment_raw = {t: data[t] for t in range(start_step,start_step + n_steps)}

        if all(len(v)>0 for v in segment_raw.values()):
            if reindex:
                segment = {i: segment_raw[t] for i,t in enumerate(range(start_step, start_step + n_steps))}
                return segment
            else :
                return segment_raw

    raise RuntimeError(f"❌ Không tìm được đoạn {n_steps} step hợp lệ sau {max_trials} lần thử")

if __name__ =="__main__":
    # segment_raw, t = get_random_300(data, 301, reindex=False)
    # print(t[0])
    
    # print(segment_raw[t[0]]==data[t[0]])
    pass