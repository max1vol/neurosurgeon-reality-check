"""Corroborate a table washer against a nearby, taller nut silhouette."""
import numpy as np

from .goal_vision import source_masks
from .tray_nut import NUT_MODELS, darker_nut_masks, nut_silhouette_errors, parked_nut_fit


def corroborates_table_washer(fixture, views, center):
    """Check a center already supported by the multiview washer locator."""
    for masks in (source_masks(views), darker_nut_masks(views)):
        for model in NUT_MODELS:
            fit = parked_nut_fit(model, fixture, center, masks)
            if (fit is None or fit.error >= 2.15
                    or np.linalg.norm(fit.center[:2] - center[:2]) >= .024):
                continue
            support = nut_silhouette_errors(fit, model, masks)
            if len(support) >= 2 and support[1] < 2.30:
                return False
    return True
