"""Every place that the catalog states agrees with the installed scikit-learn 1.3.2. Needs its environment."""

import unittest

from devresolve.catalog.build import expected, slug
from devresolve.catalog.loader import SOURCE, read_json
from devresolve.inventory.environment import ENVIRONMENTS, PRIOR, collect, interpreter
from devresolve.inventory.triage import find


@unittest.skipIf(interpreter(ENVIRONMENTS[PRIOR]) is None, f"no comparison environment for scikit-learn {PRIOR}")
class PriorSignatureTests(unittest.TestCase):
    def test_names_parameters_and_positions(self):
        inventory = collect(ENVIRONMENTS[PRIOR], PRIOR)
        # Here a new name took over the same place, so only the keyword breaks and no place is stated.
        keyword_only_effect = {slug(item["id"]) for item in read_json(SOURCE / "candidates.json")["candidates"]
                               if any(fact["state"] == "keyword" for fact in item["triage"]["conditions"])}
        compared = 0
        for entry in expected().entries:
            with self.subTest(entry=entry.id):
                known = find(inventory, entry.symbol)
                self.assertIsNotNone(known, "The prior version has no such name.")
                self.assertEqual({entry.symbol, *entry.aliases}, {*paths(inventory, entry.symbol)})
                places = {item["name"]: item["position"] for item in known["parameters"] or ()}
                stated = {item.parameter: item.position for item in entry.conditions if item.parameter != entry.parameter}
                if entry.parameter is not None:
                    stated[entry.parameter] = entry.position
                for name, place in stated.items():
                    if name not in places:
                        # A parameter that only the target has can only be left out by an existing call.
                        self.assertEqual([item.state for item in entry.conditions if item.parameter == name], ["absent"])
                        self.assertIsNone(place)
                    elif entry.id not in keyword_only_effect:
                        self.assertEqual(place, places[name], name)
                    compared += 1
        self.assertGreater(compared, 100)


def paths(inventory, symbol):
    for path, item in inventory["names"].items():
        if symbol == path or symbol in item["aliases"]:
            return [path, *item["aliases"]]
    return []


if __name__ == "__main__":
    unittest.main()
