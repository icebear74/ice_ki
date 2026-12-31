from pathlib import Path
import sys
import unittest
from unittest.mock import MagicMock, patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from tools.geocoding import location_place_name
from tools.location import get_active_location
from tools.weather import get_weather_for_user


class LocationWeatherTests(unittest.TestCase):
    def test_exact_residence_not_nearby_reference_city(self):
        self.assertEqual(location_place_name("Ich wohne in Dinslaken."), "Dinslaken")
        self.assertIsNone(location_place_name("Das ist in der Nähe von Duisburg, Duisburg (📍 51.4350, 6.7596)"))
        self.assertIsNone(location_place_name("Wie ist das Wetter heute?"))

    def test_location_without_marker_is_geocoded_on_demand(self):
        connection = MagicMock()
        connection.__enter__.return_value.cursor.return_value.fetchall.return_value = [
            (1, "Wohnt in Dinslaken", None, None, None),
        ]
        with patch("db.connection.get_connection", return_value=connection), patch(
            "db.memory._geocode_location_fact",
            return_value={"content": "Wohnt in Dinslaken", "latitude": 51.56, "longitude": 6.73},
        ) as geocode:
            location = get_active_location("alice")
        geocode.assert_called_once_with("alice", "Wohnt in Dinslaken", 1)
        self.assertEqual(location["latitude"], 51.56)

    def test_weather_missing_location_returns_explicit_failure(self):
        with patch("tools.location.get_active_location", return_value=None):
            self.assertIn("Kein eindeutiger Wohnort", get_weather_for_user("alice"))

    def test_requested_city_never_falls_back_to_different_residence(self):
        with patch("tools.geocoding.geocode", return_value=None), patch(
            "tools.location.get_active_location",
        ) as active:
            self.assertIn("angefragte Ort", get_weather_for_user("alice", "Unbekannt"))
        active.assert_not_called()

    def test_weather_uses_resolved_coordinates(self):
        with patch("tools.location.get_active_location", return_value={
            "content": "Dinslaken", "latitude": 51.56, "longitude": 6.73,
        }), patch("tools.weather.get_current_weather", return_value={}) as current, patch(
            "tools.weather.get_daily_forecast", return_value=[],
        ):
            self.assertIn("Wetterdienst", get_weather_for_user("alice"))
        current.assert_called_once_with(51.56, 6.73)
