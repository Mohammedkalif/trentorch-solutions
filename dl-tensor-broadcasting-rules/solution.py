def broadcast_shapes(shape_a: tuple[int, ...], shape_b: tuple[int, ...]) -> tuple[int, ...] | None:
    """
    Mirrors NumPy/PyTorch's broadcasting rule for determining the
    result shape of an elementwise operation between two arrays.

    Returns:
        the broadcast result shape, or None if the two shapes are
        incompatible.
    """
    # TODO: Align the two shapes from the RIGHT by padding the shorter
    # one with 1s on the LEFT. Then, for each pair of aligned
    # dimensions: they're compatible if they're equal, or either one
    # is 1 (the size-1 dimension "stretches" to match). The result
    # dimension is max(dim_a, dim_b). If any pair is incompatible
    # (neither equal nor either 1), return None.
    diff = abs(len(shape_a) - len(shape_b))
    isAShort = False
    if len(shape_a) < len(shape_b):
        isAShort = True
    for i in range(diff):
        if isAShort:
            shape_a  = (1,)+shape_a
        else:
            shape_b = (1,)+shape_b
    result = tuple()
    for i in range(len(shape_a)):
        if shape_a[i] == shape_b[i] or shape_a[i] == 1 or shape_b[i] == 1:
            result = result+((max(shape_a[i] , shape_b[i])),)
        else:
            return None

    return result
