from app.components.timeline import timeline_svg

def test_timeline_geometry_clamps_survival_bounds():
 svg=timeline_svg(16,6,8,4,11)
 assert 'role="img"' in svg and 'reserve at 6.0 hours' in svg
 assert 'nan' not in svg.lower() and 'inf' not in svg.lower()
