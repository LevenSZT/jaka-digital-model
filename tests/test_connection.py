from pico_teleop.connection import HeadsetConnection
from pico_teleop.receiver import ReceivedPacket
from pico_teleop.schema import PicoPacket


def make_received(seq, received_at, packet_type="pose"):
    packet = PicoPacket.from_mapping(
        {
            "type": packet_type,
            "device_id": "pico-1",
            "seq": seq,
            "timestamp": received_at,
            "left": {"position": [0, 0, 0], "rotation": [0, 0, 0, 1]},
        }
    )
    return ReceivedPacket(packet=packet, remote=("127.0.0.1", 1234), received_at=received_at)


def test_connection_tracks_peer_and_timeout():
    conn = HeadsetConnection(stale_after_s=1.0)
    assert conn.snapshot(now=10.0).connected is False

    assert conn.update(make_received(1, 10.0))
    snapshot = conn.snapshot(now=10.5)
    assert snapshot.connected is True
    assert snapshot.device_id == "pico-1"
    assert snapshot.remote == ("127.0.0.1", 1234)

    snapshot = conn.snapshot(now=11.5)
    assert snapshot.connected is False


def test_connection_counts_sequence_drops():
    conn = HeadsetConnection()
    conn.update(make_received(1, 10.0))
    conn.update(make_received(4, 10.1))
    snapshot = conn.snapshot(now=10.2)
    assert snapshot.dropped_seq == 2
    assert snapshot.pose_packets == 2
