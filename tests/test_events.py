import pandas as pd

from fleet.events import add_event_flags


def test_event_flag_matches_calendar():
    frame = pd.DataFrame({"zone_id": [132, 132],
                          "timestamp": ["2026-12-10T10:00:00Z", "2026-12-11T10:00:00Z"],
                          "demand": [3, 4]})
    calendar = pd.DataFrame({"event_date": [pd.Timestamp("2026-12-10").date()],
                             "event_name": ["Arena Concert"], "event_type": ["concert"]})
    result = add_event_flags(frame, calendar)
    assert result["known_event"].tolist() == [True, False]
    assert result.loc[0, "event_names"] == "Arena Concert"
