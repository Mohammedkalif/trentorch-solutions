import numpy as np


def init_linear_params(
    rng: np.random.Generator, in_features: int, out_features: int, device: str = "cpu"
) -> dict:
    """
    Create the parameters of a linear layer as tensor records
    (dictionaries with "data", "device", "requires_grad").

    Return {"W": <record>, "b": <record>} where:
      W data: He-initialized weights of shape (in_features, out_features),
              drawn from rng.normal(0.0, np.sqrt(2.0 / in_features),
              (in_features, out_features)), then cast to float32
      b data: zeros of shape (out_features,), dtype float32
      both records: the given `device`, requires_grad=True
    """
    w = rng.normal(0.0 , np.sqrt(2.0/in_features) , (in_features , out_features))
    w = w.astype(np.float32)

    b = np.zeros(out_features , dtype = np.float32)

    return {"W" : {"data" : w , "device" : device , "requires_grad" : True} , 
            "b" : {"data" : b , "device" : device , "requires_grad" : True}
           }

def linear_forward(x: dict, params: dict) -> dict:
    """
    Compute a linear layer on tensor record `x` (data shape
    (batch, in_features)) with params {"W": record, "b": record}.

    Raise ValueError if any two of x, W, b are on different devices,
    or if x's last dimension does not equal W's first dimension.

    Return a NEW record:
      "data":          x_data @ W_data + b_data   (bias broadcast over rows)
      "device":        the shared device
      "requires_grad": True if x, W, or b requires grad, else False
    No input may be modified.
    """
    w = params["W"]
    b = params["b"]

    if x["data"].shape[-1] != w["data"].shape[0]:
        raise ValueError(
            "Expected same dimentions in X and W"
        )
    devices = {x["device"], w["device"], b["device"]}
    if len(devices) > 1:
        raise ValueError(f"devices differ: {devices}")
        
    data = x["data"] @ w["data"] + b["data"]
    return {
        "data" : data,
        "device" : x["device"],
        "requires_grad" : True if w["requires_grad"] or b["requires_grad"] or x["requires_grad"] else False
    }

def attention_weights(q: np.ndarray, k: np.ndarray) -> np.ndarray:
    """
    `q` has shape (n_q, d) and `k` has shape (n_k, d).
    Return an array of shape (n_q, n_k): the row-wise softmax of
    (q @ k.T) / sqrt(d), computed with the max-subtraction trick for
    numerical stability (subtract each row's maximum before applying
    np.exp). Use axis-based aggregation and np.newaxis; no Python loops.

    Raise ValueError if q and k have different last dimensions.
    Inputs must not be modified.
    """
    if q.shape[-1] != k.shape[-1]:
        raise ValueError(
            "Differs in last dimention"
        )

    d = q.shape[-1]
    score = q@k.T/np.sqrt(d)
    scoreStable = score - score.max(axis = 1 , keepdims = True)
    expScore = np.exp(scoreStable)
    return expScore / expScore.sum(axis = 1 , keepdims = True)
