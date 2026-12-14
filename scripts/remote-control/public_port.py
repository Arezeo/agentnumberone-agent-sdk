"""One fixed UDP port for the media path, for a runner behind a port map.

A rented GPU host usually sits behind a port map: PUBLIC_IP:PUBLIC_PORT leads to one port inside the
machine. aiortc binds a random port and learns its outside address only from a STUN server, so the
browser is never told an address it can reach and media validation times out. With announce(), the
first IPv4 socket binds LOCAL_PORT and the mapped public address joins the runner's ICE candidates.

If the port is busy (the previous session is still closing), that session gets a random port as
before. This reaches into aioice (installed with the pinned aiortc): get_component_candidates binds
its sockets through loop.create_datagram_endpoint.
"""
import asyncio
import ipaddress

from aioice import ice
from aioice.candidate import Candidate, candidate_foundation, candidate_priority

_gather = ice.Connection.get_component_candidates


def public_address(value):
    """Parse IPv4:PORT, such as 203.0.113.5:41234."""
    host, _, port = value.rpartition(":")
    if not 1 <= int(port) <= 65535:
        raise ValueError("Use a port between 1 and 65535.")
    return str(ipaddress.IPv4Address(host)), int(port)


def announce(local_port, address):
    host, port = address
    lock = asyncio.Lock()  # one gathering at a time may borrow the loop's socket call

    async def gather(connection, component, addresses, timeout=5):
        async with lock:
            loop = asyncio.get_running_loop()
            bind = loop.create_datagram_endpoint
            bound = []

            async def endpoint(factory, local_addr=None, **options):
                if local_addr and not bound and ipaddress.ip_address(local_addr[0]).version == 4:
                    try:
                        result = await bind(factory, local_addr=(local_addr[0], local_port), **options)
                        bound.append(local_addr[0])
                        return result
                    except OSError as error:
                        print(f"UDP port {local_port} is not free ({error.strerror}); using a random port.", flush=True)
                return await bind(factory, local_addr=local_addr, **options)

            loop.create_datagram_endpoint = endpoint
            try:
                candidates = await _gather(connection, component, addresses, timeout)
            finally:
                del loop.create_datagram_endpoint
        if bound:
            candidates.append(Candidate(
                foundation=candidate_foundation("srflx", "udp", host), component=component, transport="udp",
                priority=candidate_priority(component, "srflx"), host=host, port=port, type="srflx",
                related_address=bound[0], related_port=local_port))
        return candidates

    ice.Connection.get_component_candidates = gather
