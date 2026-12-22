from pico_teleop.schema import PicoPacket


def test_parse_minimal_packet():
    packet = PicoPacket.from_mapping(
        {
            "timestamp": 1.25,
            "seq": 7,
            "left": {
                "valid": True,
                "position": [1, 2, 3],
                "rotation": [0, 0, 0, 1],
                "trigger": 0.5,
                "grip": 0.2,
            },
            "right": {
                "position": [4, 5, 6],
                "quat": [0.1, 0.2, 0.3, 0.9],
                "primary": True,
            },
        }
    )

    assert packet.timestamp == 1.25
    assert packet.seq == 7
    assert packet.left is not None
    assert packet.left.position == (1.0, 2.0, 3.0)
    assert packet.left.rotation_xyzw == (0.0, 0.0, 0.0, 1.0)
    assert packet.left.trigger == 0.5
    assert packet.right is not None
    assert packet.right.primary_button is True
