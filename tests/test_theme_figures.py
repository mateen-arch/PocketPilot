from io import BytesIO

import numpy as np
from PIL import Image

from app.insights.theme_figures import themed_figure_bytes


def test_saved_plot_recolors_canvas_axes_and_grid_but_keeps_model_color():
    image = Image.new('RGB', (4, 1))
    image.putdata([(255,255,255),(0,0,0),(220,220,220),(15,180,120)])
    source = BytesIO(); image.save(source, format='PNG')
    dark = np.asarray(Image.open(BytesIO(themed_figure_bytes(source.getvalue(), True))))
    assert tuple(dark[0,0]) == (16,25,24)
    assert tuple(dark[0,1]) == (231,238,234)
    assert tuple(dark[0,2]) == (52,69,64)
    assert tuple(dark[0,3]) == (15,180,120)
    light = np.asarray(Image.open(BytesIO(themed_figure_bytes(source.getvalue(), False))))
    assert tuple(light[0,0]) == (244,243,237)
