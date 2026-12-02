from __future__ import annotations

import enum
import logging
import socket
import struct
import typing
from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Any, Callable, Iterable, Optional, Type

logger = logging.getLogger(__name__)


class Command(enum.IntEnum):
    """Commands supported by the Franka robot interface protocol"""

    kConnect = 0


class ConnectStatus(enum.IntEnum):
    """Connection status codes for the Franka protocol"""

    kSuccess = 0
    kIncompatibleLibraryVersion = 1


class NonBlockingReceiver:
    """Accumulates data from a non-blocking socket until a complete message is available."""

    def __init__(self, sock: socket.socket):
        self.sock = sock
        self.buffer = bytearray()

    def receive(self, expected_size: int) -> Optional[bytes]:
        remaining = expected_size - len(self.buffer)
        if remaining > 0:
            try:
                chunk = self.sock.recv(65536)
                if not chunk:
                    raise ConnectionError("Socket closed")
                self.buffer.extend(chunk)
            except BlockingIOError:
                pass

        if len(self.buffer) >= expected_size:
            data = bytes(self.buffer[:expected_size])
            self.buffer = self.buffer[expected_size:]
            return data
        return None


class MessageReceiver:
    """
    Reassembles length-prefixed messages from a non-blocking socket into (header, payload) pairs.
    """

    def __init__(
        self,
        sock: socket.socket,
        decode_command: Callable[[int], Any],
        command_type_struct: str = "I",
    ):
        self.__receiver = NonBlockingReceiver(sock)
        self.__current_header = None
        self.__decode_command = decode_command
        self.__command_type_struct = command_type_struct

    def receive(self) -> tuple[Optional[MessageHeader], Optional[bytes]]:
        if self.__current_header is None:
            header_data = self.__receiver.receive(
                MessageHeader.get_header_size(self.__command_type_struct)
            )
            if header_data:
                self.__current_header = MessageHeader.from_bytes(
                    header_data,
                    self.__decode_command,
                    command_type_struct=self.__command_type_struct,
                )
                payload_size = self.__current_header.payload_size
                if payload_size == 0:
                    header = self.__current_header
                    self.__current_header = None
                    return header, None
            else:
                return None, None

        if self.__current_header is not None:
            payload_size = self.__current_header.payload_size
            payload_data = self.__receiver.receive(payload_size)
            if payload_data:
                header = self.__current_header
                self.__current_header = None
                return header, payload_data

        return None, None


@dataclass
class MessageHeader:
    """
    Represents the message header structure from libfranka.
    All messages begin with this 12-byte header.
    """

    command: Any  # Decoded command type, or the raw command ID if it is unknown
    command_id: int  # Unique command identifier (uint32)
    payload_size: int  # Size of the payload following the header
    wire_command: int = -1  # Command type as transmitted

    @classmethod
    def from_bytes(
        cls,
        data: bytes,
        decode_command: Callable[[int], Any],
        command_type_struct: str = "I",
    ) -> "MessageHeader":
        """Parse header from binary data using little-endian format"""
        command, command_id, size = struct.unpack(cls._get_struct_format(command_type_struct), data)
        decoded = decode_command(command)
        return cls(
            decoded if decoded is not None else command,
            command_id,
            size - cls.get_header_size(command_type_struct),
            command,
        )

    def to_bytes(self, wire_command: int, command_type_struct: str = "I") -> bytes:
        """Convert header to binary format using little-endian"""
        return struct.pack(
            self._get_struct_format(command_type_struct),
            wire_command,
            self.command_id,
            self.get_header_size(command_type_struct) + self.payload_size,
        )

    @classmethod
    def _get_struct_format(cls, command_type_struct: str = "I"):
        return f"<{command_type_struct}II"

    @classmethod
    def get_header_size(cls, command_type_struct: str = "I"):
        return struct.calcsize(cls._get_struct_format(command_type_struct))


@dataclass
class BaseCommand(ABC):
    command_id: int
    client_socket: "socket.socket"

    command_type: typing.ClassVar[Any]

    def reply(
        self,
        server: "FrankaServer",
        status: typing.Union[enum.IntEnum, int],
        payload: bytes = b"",
    ) -> None:
        """Send a standard command response with status and an optional payload."""
        server.send_response(
            self.command_type, self.command_id, status, payload, client_socket=self.client_socket
        )

    @classmethod
    def from_bytes(
        cls, data: bytes, command_id: int, client_socket: "socket.socket"
    ) -> "BaseCommand":
        raise NotImplementedError

    @abstractmethod
    def handle(self, server: "FrankaServer"):
        pass


@dataclass
class ConnectCommand(BaseCommand):
    """Represents a Connect command request"""

    version: int
    network_udp_port: int

    command_type = Command.kConnect

    @classmethod
    def from_bytes(
        cls, data: bytes, command_id: int, client_socket: "socket.socket"
    ) -> "ConnectCommand":
        if len(data) >= 4:
            version, network_udp_port = struct.unpack("<HH", data[:4])
            return cls(command_id, client_socket, version, network_udp_port)
        raise ValueError("Payload too short for Connect command")

    def handle(self, server: "FrankaServer"):
        server._handle_connect(self)


class FrankaServer(ABC):
    """
    Base class for a non-blocking TCP/UDP server implementing the libfranka wire protocol.

    Subclasses that support multiple protocol versions override _select_version, which is called
    with the version the client announces in its Connect request, and the command/status encoding
    hooks (_decode_command, _encode_command, _encode_status).
    """

    def __init__(
        self,
        hostname_candidates: Iterable[str],
        command_port: int,
        command_class_map: dict[enum.IntEnum, Type[BaseCommand]],
        library_version: int,
        command_type_struct: str = "I",
        state_message_id_type_struct: str = "Q",
        status_type_struct: str = "B",
    ):
        self.__hostname: str | None = None
        self.__hostname_candidates = hostname_candidates
        self.__server_socket: Optional[socket.socket] = None

        self.__tcp_socket: Optional[socket.socket] = None
        self.__udp_socket: Optional[socket.socket] = None
        self.__client_address: Optional[str] = None
        self.__client_udp_port: Optional[int] = None

        self.__message_id: int = 0
        self.__tcp_receiver: Optional[MessageReceiver] = None
        self.__udp_receiver: Optional[NonBlockingReceiver] = None
        self.__command_port = command_port

        self.__command_class_map = {
            **command_class_map,
            Command.kConnect: ConnectCommand,
        }
        self.__command_type_map = {e.value: e for e in self.__command_class_map.keys()}
        self.__library_version = library_version
        self.__command_type_struct = command_type_struct
        self.__state_message_id_type_struct = state_message_id_type_struct
        self.__status_type_struct = status_type_struct

    def init(self):
        """Bind the TCP server socket to the first available hostname candidate."""
        if self.__server_socket:
            return
        tested_candidates = []
        for hostname in self.__hostname_candidates:
            server_socket = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
            server_socket.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
            try:
                tested_candidates.append(hostname)
                server_socket.bind((hostname, self.__command_port))
                self._bind_children(hostname)
                self.__server_socket = server_socket
                self.__hostname = hostname
                break
            except OSError:
                server_socket.close()
        else:
            if len(tested_candidates) > 5:
                tested_candidates = tested_candidates[:5]
                tested_candidates.append("...")
            raise OSError(
                f"Could not find available hostname among {len(tested_candidates)} "
                f"tested candidates: {', '.join(tested_candidates)}"
            )
        self.__server_socket.listen(1)
        self.__server_socket.setblocking(False)
        self.reset_state()

    def cleanup(self):
        """Close the server socket."""
        if self.__server_socket:
            try:
                self.__server_socket.close()
            except OSError:
                pass
            self.__server_socket = None

    def reset_state(self):
        """Close the current client connection and reset all per-session state."""
        if self.__tcp_socket:
            try:
                self.__tcp_socket.close()
            except OSError:
                pass
        self.__tcp_socket = None

        if self.__udp_socket:
            try:
                self.__udp_socket.close()
            except OSError:
                pass
        self.__udp_socket = None

        self.__client_address = None
        self.__client_udp_port = None
        self.__tcp_receiver = None
        self.__udp_receiver = None
        self.__message_id = 0
        self._reset_state()

    def _select_version(self, client_version: int) -> Optional[int]:
        """
        Return the protocol version to use for a client announcing client_version, or None if the
        client is incompatible.
        """
        return client_version if client_version == self.__library_version else None

    def _on_connect(self, version: int) -> None:
        """Called after a client connected successfully with the given protocol version."""

    def _decode_command(self, wire_command: int) -> Optional[enum.IntEnum]:
        """Map a command ID received over the wire to a command type."""
        return self.__command_type_map.get(wire_command)

    def _encode_command(self, command: enum.IntEnum) -> int:
        """Map a command type to the command ID sent over the wire."""
        return command.value

    def _encode_status(self, status: typing.Union[enum.IntEnum, int]) -> int:
        """Map a response status to its value on the wire."""
        return int(status)

    def _handle_connect(self, cmd: ConnectCommand) -> None:
        if self.udp_connected:
            logger.warning("Received connect command but already connected.")
            return

        version = self._select_version(cmd.version)
        if version is None:
            logger.warning(
                f"Rejecting client on port {self.__command_port}: incompatible library version "
                f"(client version: {cmd.version}, server version: {self.__library_version})."
            )
            self.__send_connect_response(
                cmd, ConnectStatus.kIncompatibleLibraryVersion, self.__library_version
            )
            return

        self.__library_version = version
        self._on_connect(version)
        self.__send_connect_response(cmd, ConnectStatus.kSuccess, version)
        self._setup_udp_connection(cmd.network_udp_port)

    def __send_connect_response(
        self, cmd: ConnectCommand, status: ConnectStatus, version: int
    ) -> None:
        payload = struct.pack(f"<{self.__status_type_struct}H", status.value, version)
        header = MessageHeader(Command.kConnect, cmd.command_id, len(payload))
        try:
            cmd.client_socket.sendall(
                header.to_bytes(Command.kConnect.value, self.__command_type_struct) + payload
            )
        except OSError as e:
            logger.error(f"Error sending Connect response: {e}")

    def send_response(
        self,
        command: enum.IntEnum,
        command_id: int,
        status: typing.Union[enum.IntEnum, int],
        payload: bytes = b"",
        client_socket: Optional[socket.socket] = None,
    ) -> None:
        """Send a command response consisting of a header, the status and an optional payload."""
        sock = client_socket if client_socket is not None else self.__tcp_socket
        if sock is None:
            return
        wire_command = (
            self._encode_command(command) if isinstance(command, enum.Enum) else int(command)
        )
        status_name = status.name if isinstance(status, enum.Enum) else str(status)
        try:
            status_bytes = struct.pack(f"<{self.__status_type_struct}", self._encode_status(status))
            header = MessageHeader(command, command_id, len(status_bytes) + len(payload))
            message = (
                header.to_bytes(wire_command, self.__command_type_struct) + status_bytes + payload
            )
            sock.sendall(message)
            logger.info(
                f"Sent {getattr(command, 'name', command)} response: command_id={command_id}, "
                f"status={status_name}, payload={len(payload)} bytes"
            )
        except Exception as e:
            logger.error(
                f"Error sending {getattr(command, 'name', command)} response: {e}", exc_info=True
            )

    def _setup_udp_connection(self, network_udp_port: int):
        self.__client_udp_port = network_udp_port

        self.__udp_socket = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        self.__udp_socket.bind(("0.0.0.0", 0))
        self.__udp_socket.setblocking(False)
        self.__udp_receiver = NonBlockingReceiver(self.__udp_socket)
        self.__message_id = 0

        logger.info(f"Client connected. UDP port: {self.__client_udp_port}")

    def process_commands(self):
        self._pre_process_commands()
        self.__process_tcp_commands()
        self._process_udp_commands()
        self._post_process_commands()

    def __process_tcp_commands(self):
        if not self.tcp_connected:
            try:
                client_sock, addr = self.__server_socket.accept()
                client_sock.setblocking(False)
                client_sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
                # Detect half-open connections from remote clients via TCP keepalive
                # (probes are answered by the peer's kernel, so clients paused in a
                # debugger are unaffected). Dead peers surface as a ConnectionError in
                # __process_tcp_commands after ~11s.
                client_sock.setsockopt(socket.SOL_SOCKET, socket.SO_KEEPALIVE, 1)
                if hasattr(socket, "TCP_KEEPIDLE"):
                    client_sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_KEEPIDLE, 5)
                elif hasattr(socket, "TCP_KEEPALIVE"):  # macOS
                    client_sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_KEEPALIVE, 5)
                if hasattr(socket, "TCP_KEEPINTVL"):
                    client_sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_KEEPINTVL, 2)
                if hasattr(socket, "TCP_KEEPCNT"):
                    client_sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_KEEPCNT, 3)

                self.reset_state()
                self.__tcp_socket = client_sock
                self.__tcp_receiver = MessageReceiver(
                    self.__tcp_socket,
                    self._decode_command,
                    command_type_struct=self.__command_type_struct,
                )
                self.__client_address = addr[0]
                logger.info(f"Accepted new connection from {addr} on port {self.__command_port}")
            except BlockingIOError:
                return

        try:
            header, payload = self.__tcp_receiver.receive()
        except ConnectionError:
            logger.info(f"Client {self.__client_address} disconnected.")
            self.reset_state()
            return
        if header:
            if header.command != Command.kConnect and not self.udp_connected:
                logger.warning("Received command before connect.")
                return

            # Unknown command IDs are kept as plain ints, which must not match IntEnum keys
            command_class = (
                self.__command_class_map.get(header.command)
                if isinstance(header.command, enum.Enum)
                else None
            )
            if command_class:
                cmd = command_class.from_bytes(payload or b"", header.command_id, self.__tcp_socket)
                cmd.handle(self)
            else:
                # Reject unknown commands, so that the client does not wait for a response forever
                logger.warning(
                    f"Unhandled command: {getattr(header.command, 'name', header.command)} "
                    f"(wire ID {header.wire_command}), rejecting it."
                )
                self.send_response(header.wire_command, header.command_id, 1)

    def _process_udp_commands(self) -> bool:
        if not self.udp_connected:
            return False

        expected_size = self._udp_command_size()

        while True:
            data = self.__udp_receiver.receive(expected_size)
            if data:
                self._handle_udp_command(data)
            else:
                break

    def send_state(self):
        """Serialize and send the current state over UDP to the connected client."""
        if not self.udp_connected:
            return

        state_bytes = self._get_state_bytes()
        message_id_bytes = struct.pack(f"<{self.__state_message_id_type_struct}", self.__message_id)
        self.__udp_socket.sendto(
            message_id_bytes + state_bytes,
            (self.__client_address, self.__client_udp_port),
        )
        self.__message_id += 1

    @abstractmethod
    def _get_state_bytes(self):
        pass

    def _udp_command_size(self) -> int:
        """Size of a UDP command datagram sent by the client."""
        return 0

    def _reset_state(self):
        pass

    def _handle_udp_command(self, command_data: bytes):
        pass

    def _bind_children(self, hostname: str):
        pass

    def _post_process_commands(self):
        pass

    def _pre_process_commands(self):
        pass

    @property
    def udp_connected(self):
        return self.__udp_socket is not None

    @property
    def tcp_connected(self):
        return self.__tcp_socket is not None

    @property
    def _tcp_socket(self):
        return self.__tcp_socket

    @property
    def hostname(self):
        return self.__hostname

    @property
    def library_version(self) -> int:
        """Protocol version of the current client connection (or the default version)."""
        return self.__library_version

    def _set_library_version(self, version: int) -> None:
        self.__library_version = version
