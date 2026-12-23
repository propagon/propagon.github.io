"""The program behind :class:`propagon.stack.NetworkSpace`. It needs nothing
but Python, and runs in processes of its own:

    python _space.py hold FD ADDRESS PREFIX MTU QUEUE    keeps a network namespace with a TUN device open
    python _space.py enter PID COMMAND ...               runs a command in it
"""
import ctypes
import os
import socket
import struct
import sys

try:
    import fcntl
except ImportError:                                                   # Windows: nothing here works, but it can be read
    fcntl = None

TUNSETIFF, IFF_TUN, IFF_NO_PI = 0x400454CA, 1, 0x1000
SIOCSIFADDR, SIOCSIFNETMASK, SIOCSIFFLAGS, SIOCSIFMTU = 0x8916, 0x891C, 0x8914, 0x8922
SIOCADDRT = 0x890B
RTM_NEWLINK, IFLA_TXQLEN = 16, 13
CLONE_NEWUSER, CLONE_NEWNET = 0x10000000, 0x40000000


def _call(name, *args):
    libc = ctypes.CDLL(None, use_errno=True)
    if getattr(libc, name)(*args):
        e = ctypes.get_errno()
        raise OSError(e, f"{name}: {os.strerror(e)}")


def _address(a: str) -> bytes:
    return struct.pack("HH4s8x", socket.AF_INET, 0, socket.inet_aton(a))


def _queue(name: str, n: int):
    """Set the length of a device's queue. Only netlink allows that in a user
    namespace, the ioctl does not."""
    with socket.socket(socket.AF_NETLINK, socket.SOCK_RAW, socket.NETLINK_ROUTE) as s:
        s.bind((0, 0))
        body = struct.pack("BxHiII", 0, 0, socket.if_nametoindex(name), 0, 0) + struct.pack("HHI", 8, IFLA_TXQLEN, n)
        s.send(struct.pack("IHHII", 16 + len(body), RTM_NEWLINK, 1 | 4, 1, 0) + body)            # request, answer
        code = struct.unpack_from("i", s.recv(4096), 16)[0]
    if code:
        raise OSError(-code, f"queue of {name}: {os.strerror(-code)}")


def open_tun(name: str, address: str, prefix: int, mtu: int, queue: int, everything: bool) -> int:
    """Make the TUN device ``name`` in this namespace; returns its file
    descriptor. ``everything``: it gets the default route."""
    if fcntl is None or not sys.platform.startswith("linux"):
        raise OSError("TUN devices of this kind need Linux")
    fd = os.open("/dev/net/tun", os.O_RDWR | os.O_NONBLOCK)
    label = name.encode().ljust(16, b"\0")
    fcntl.ioctl(fd, TUNSETIFF, label + struct.pack("H22x", IFF_TUN | IFF_NO_PI))
    mask = socket.inet_ntoa(struct.pack(">I", 0xFFFFFFFF << 32 - prefix & 0xFFFFFFFF))
    try:                                                              # programs of these addresses only: no IPv6
        with open(f"/proc/sys/net/ipv6/conf/{name}/disable_ipv6", "w") as f:
            f.write("1")
    except OSError:
        pass
    with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as s:
        for request, a in ((SIOCSIFADDR, address), (SIOCSIFNETMASK, mask)):
            fcntl.ioctl(s, request, label + _address(a) + bytes(8))
        fcntl.ioctl(s, SIOCSIFMTU, label + struct.pack("i20x", mtu))
        fcntl.ioctl(s, SIOCSIFFLAGS, label + struct.pack("H22x", 1 | 64))                      # up, running
        if everything:                                                # struct rtentry
            dev = ctypes.create_string_buffer(name.encode())
            zero = _address("0.0.0.0")
            fcntl.ioctl(s, SIOCADDRT, struct.pack("@L16s16s16sHhLPhPLLH", 0, zero, zero, zero, 1, 0, 0, 0, 0,
                                                  ctypes.addressof(dev), 0, 0, 0))
    _queue(name, queue)
    return fd


def _loopback():
    with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as s:
        fcntl.ioctl(s, SIOCSIFFLAGS, b"lo".ljust(16, b"\0") + struct.pack("H22x", 1 | 64))


def hold(channel: socket.socket, address: str, prefix: int, mtu: int, queue: int):
    """Open the namespace, send the TUN device through ``channel`` and wait
    until its other end is closed."""
    try:
        uid, gid = os.getuid(), os.getgid()
        try:
            _call("unshare", CLONE_NEWNET)
        except PermissionError:                                       # not root: a user namespace gives the rights
            _call("unshare", CLONE_NEWUSER | CLONE_NEWNET)
            for name, text in (("setgroups", "deny"), ("uid_map", f"0 {uid} 1"), ("gid_map", f"0 {gid} 1")):
                with open(f"/proc/self/{name}", "w") as f:
                    f.write(text)
        _loopback()
        fd = open_tun("tun0", address, prefix, mtu, queue, True)
    except OSError as e:
        channel.sendall(f"error {e}".encode())
        return
    socket.send_fds(channel, [b"ready"], [fd])
    os.close(fd)
    channel.recv(1)


def enter(pid: str, command: list):
    """Become ``command`` in the namespaces of the process ``pid``."""
    for kind in ("user", "net"):
        here, there = f"/proc/self/ns/{kind}", f"/proc/{pid}/ns/{kind}"
        if os.stat(here).st_ino != os.stat(there).st_ino:
            fd = os.open(there, os.O_RDONLY)
            _call("setns", fd, 0)
            os.close(fd)
    try:
        os.execvp(command[0], command)
    except OSError as e:
        print(f"{command[0]}: {e.strerror}", file=sys.stderr)
        sys.exit(127)


if __name__ == "__main__":
    if sys.argv[1] == "hold":
        hold(socket.socket(fileno=int(sys.argv[2])), sys.argv[3], *map(int, sys.argv[4:7]))
    else:
        enter(sys.argv[2], sys.argv[3:])
