from __future__ import annotations

import asyncio
import ssl
from datetime import UTC, datetime, timedelta

import anyio
import httpx
import pytest
from cryptography import x509
from cryptography.hazmat.primitives import hashes, serialization
from cryptography.hazmat.primitives.asymmetric import ec
from cryptography.x509.oid import NameOID

from forge.research.fetcher import (
    FetcherError,
    SafeDocumentFetcher,
    SafeHTTPTransport,
    SSRFSecurityError,
)


@pytest.mark.anyio
async def test_clients_with_mounts_or_custom_transports_require_explicit_test_opt_in():
    mock = httpx.MockTransport(lambda request: httpx.Response(200))
    for transport in (None, mock, SafeHTTPTransport()):
        async with httpx.AsyncClient(
            transport=transport, mounts={"https://": mock}, trust_env=False
        ) as client:
            with pytest.raises(ValueError, match="allow_unsafe_test_client=True"):
                SafeDocumentFetcher(client=client)


def test_transport_rejects_unverified_tls():
    context = ssl.SSLContext(ssl.PROTOCOL_TLS_CLIENT)
    context.check_hostname = False
    context.verify_mode = ssl.CERT_NONE
    with pytest.raises(ValueError, match="requires TLS certificate and hostname verification"):
        SafeHTTPTransport(ssl_context=context)


def _tls_contexts(tmp_path, host):
    key = ec.generate_private_key(ec.SECP256R1())
    name = x509.Name([x509.NameAttribute(NameOID.COMMON_NAME, host)])
    now = datetime.now(UTC)
    cert = (
        x509.CertificateBuilder()
        .subject_name(name)
        .issuer_name(name)
        .public_key(key.public_key())
        .serial_number(x509.random_serial_number())
        .not_valid_before(now - timedelta(days=1))
        .not_valid_after(now + timedelta(days=1))
        .add_extension(x509.SubjectAlternativeName([x509.DNSName(host)]), critical=False)
        .sign(key, hashes.SHA256())
    )
    cert_path, key_path = tmp_path / "cert.pem", tmp_path / "key.pem"
    cert_path.write_bytes(cert.public_bytes(serialization.Encoding.PEM))
    key_path.write_bytes(key.private_bytes(
        serialization.Encoding.PEM, serialization.PrivateFormat.PKCS8,
        serialization.NoEncryption(),
    ))
    server = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
    server.load_cert_chain(cert_path, key_path)
    client = ssl.create_default_context(cafile=str(cert_path))
    return server, client


@pytest.mark.anyio
@pytest.mark.parametrize("public_ip,blocked_ip", [
    ("93.184.216.34", "127.0.0.1"),
    ("2606:4700:4700::1111", "::1"),
])
async def test_real_transport_pins_ip_and_verifies_original_tls_hostname(
    tmp_path, monkeypatch, public_ip, blocked_ip
):
    hostname = "docs.forge-fixture.org"
    server_context, client_context = _tls_contexts(tmp_path, hostname)
    sni, requests, connections = [], [], []
    server_context.set_servername_callback(lambda stream, name, context: sni.append(name))

    async def handle(reader, writer):
        try:
            requests.append(await reader.readuntil(b"\r\n\r\n"))
            writer.write(
                b"HTTP/1.1 200 OK\r\nContent-Type: text/plain\r\n"
                b"Content-Length: 2\r\nConnection: close\r\n\r\nOK"
            )
            await writer.drain()
        finally:
            writer.close()

    server = await asyncio.start_server(handle, "127.0.0.1", 0, ssl=server_context)
    async with server, asyncio.timeout(10):
        port = server.sockets[0].getsockname()[1]
        connect_tcp = anyio.connect_tcp

        async def route_fixture_ip(remote_host, remote_port, **kwargs):
            connections.append((remote_host, remote_port))
            assert remote_host == public_ip
            return await connect_tcp("127.0.0.1", remote_port, **kwargs)

        # Only the final socket route is substituted. HTTP parsing, TLS and
        # certificate verification use the normal Forge/httpcore request path.
        monkeypatch.setattr(anyio, "connect_tcp", route_fixture_ip)
        monkeypatch.setattr(httpx, "create_ssl_context", lambda **kwargs: client_context)
        answers = iter([public_ip, blocked_ip, public_ip, public_ip])

        def resolver(host, target_port):
            assert target_port == port
            return [next(answers)]

        fetcher = SafeDocumentFetcher(dns_resolver=resolver)
        url = f"https://{hostname}:{port}/docs"
        assert await fetcher.fetch(url) == (url, "text/plain", "OK")
        assert sni == [hostname]
        assert f"Host: {hostname}:{port}\r\n".encode() in requests[0]

        with pytest.raises(SSRFSecurityError):
            await fetcher.fetch(url)
        assert connections == [(public_ip, port)]

        with pytest.raises(FetcherError, match="certificate verification failed"):
            await fetcher.fetch(f"https://other.forge-fixture.org:{port}/docs")
        assert sni[-1] == "other.forge-fixture.org"

        monkeypatch.setattr(httpx, "create_ssl_context", lambda **kwargs: ssl.create_default_context())
        with pytest.raises(FetcherError, match="certificate verification failed"):
            await fetcher.fetch(url)
        assert len(requests) == 1


@pytest.mark.anyio
async def test_redirect_to_prohibited_destination_rejected_before_connection():
    seen = []

    def handler(request):
        seen.append(request.url.host)
        return httpx.Response(302, headers={"Location": "http://10.0.0.1/internal"})

    fetcher = SafeDocumentFetcher(
        test_transport=httpx.MockTransport(handler),
        dns_resolver=lambda host, port: ["93.184.216.34" if host == "public-site.org" else host],
    )
    with pytest.raises(SSRFSecurityError):
        await fetcher.fetch("https://public-site.org/redirect")
    assert seen == ["public-site.org"]
