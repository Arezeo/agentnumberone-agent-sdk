import asyncio
from pathlib import Path
import socket
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts" / "remote-control"))
from aioice import ice
import public_port


class PublicPortTests(unittest.TestCase):
    def setUp(self):
        self.addCleanup(setattr, ice.Connection, "get_component_candidates", ice.Connection.get_component_candidates)
        with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as probe:
            probe.bind(("127.0.0.1", 0))
            self.port = probe.getsockname()[1]
        public_port.announce(self.port, ("203.0.113.5", 41234))

    def test_the_mapped_address_is_offered_and_a_busy_port_falls_back(self):
        async def gather():
            first, second = ice.Connection(ice_controlling=False), ice.Connection(ice_controlling=False)
            try:
                return (await first.get_component_candidates(1, ["127.0.0.1"]),
                        await second.get_component_candidates(1, ["127.0.0.1"]))
            finally:
                await first.close()
                await second.close()
        mapped, busy = asyncio.run(gather())
        self.assertEqual([(c.type, c.host, c.port) for c in mapped],
                         [("host", "127.0.0.1", self.port), ("srflx", "203.0.113.5", 41234)])
        self.assertEqual((mapped[1].related_address, mapped[1].related_port), ("127.0.0.1", self.port))
        self.assertEqual([c.type for c in busy], ["host"])
        self.assertNotEqual(busy[0].port, self.port)

    def test_public_address(self):
        self.assertEqual(public_port.public_address("203.0.113.5:41234"), ("203.0.113.5", 41234))
        for value in ("203.0.113.5", "example.com:5000", "203.0.113.5:0", "203.0.113.5:70000"):
            with self.subTest(value=value), self.assertRaises(ValueError):
                public_port.public_address(value)


if __name__ == "__main__":
    unittest.main()
