"""Current single-channel and five-channel 3D DenseNet-121 architectures."""


def build_densenet(habitat_guided=False):
    """Return an untrained binary classifier producing one logit per volume.

    The habitat-guided input is CT, H1, H2, H3, H4, in that order.
    This is an architecture constructor, not a trained prediction model.
    """
    from monai.networks.nets import DenseNet121

    return DenseNet121(
        spatial_dims=3,
        in_channels=5 if habitat_guided else 1,
        out_channels=1,
    )
