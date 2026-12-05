from app.components.gauges import gauge_svg

def test_gauge_geometry_is_bounded_and_named():
 for value,budget in [(0,10),(5,10),(40,10)]:
  svg=gauge_svg('Battery',value,budget,'mAh','Watch')
  assert 'role="meter"' in svg and 'aria-valuenow=' in svg and 'aria-label="Battery' in svg
  assert 'nan' not in svg.lower() and 'inf' not in svg.lower()
