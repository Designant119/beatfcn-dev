"""Clock policies shared by ingestion, validation and export."""

CLOCK_MODES = ('original', 'acoustic')


def check_clock_mode(mode):
    if mode not in CLOCK_MODES:
        raise ValueError(f'Unknown clock mode {mode!r}, expected one of {CLOCK_MODES}')


def clear_acoustic_fields(row):
    """Remove cached diagnostics and decisions from a draft ingestion row."""
    for key in ('offset', 'offset_decision', 'offset_disagreement'):
        row.pop(key, None)


def row_clock_mode(row):
    """Only a clean absence of clock metadata identifies an original-clock row.

    A partial acoustic record must not bypass an offset-v2 admission check.
    """
    if 'offset_decision' not in row and 'offset' not in row:
        return 'original'
    decision = row.get('offset_decision')
    if isinstance(decision, dict) and decision.get('decision_version') == 2:
        return 'acoustic'
    return None


def preview_correction_ms(row):
    """Saved previews undo only the codec constant, never the chart residual."""
    if row_clock_mode(row) == 'original':
        return 0
    decision = row.get('offset_decision')
    if not isinstance(decision, dict) or type(decision.get('c_ms')) is not int:
        raise ValueError('Incomplete acoustic clock metadata for preview')
    return decision['c_ms']
