from app.components.brand import favicon_state


def test_favicon_title_states_are_pure_and_fall_back_to_neutral():
    assert favicon_state('neutral') == ('#147d78', 'PocketPilot')
    assert favicon_state('safe') == ('#16734c', '(OK) PocketPilot')
    assert favicon_state('watch') == ('#99620a', '(Watch) PocketPilot')
    assert favicon_state('risk') == ('#b53f48', '(Risk) PocketPilot')
    assert favicon_state('unexpected') == favicon_state('neutral')
