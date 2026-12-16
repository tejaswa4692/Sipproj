"""Wireless link with random packet loss."""
import random
import config


def transmit(packets):
    return [p for p in packets if random.random() > config.PACKET_LOSS]
