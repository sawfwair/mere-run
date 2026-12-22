import ArgumentParser
import Foundation
#if canImport(FoundationNetworking)
import FoundationNetworking
#endif
#if canImport(Darwin)
import Darwin
#else
import Glibc
#endif

extension OpenWebUIQuickstart {
    mutating func validate() throws {
        host = try Self.bindAddress(host, option: "--host")
        webuiHost = try Self.bindAddress(webuiHost, option: "--webui-host")
        guard APIServe.isLoopbackHost(webuiHost) else {
            throw ValidationError("Open WebUI quickstart requires a loopback --webui-host. Use a TLS proxy for remote access.")
        }
        guard (1...65_535).contains(port), (1...65_535).contains(webuiPort) else {
            throw ValidationError("Choose --port and --webui-port values between 1 and 65535.")
        }
        if port == webuiPort && (host == webuiHost || host == "0.0.0.0" || host == "::") {
            throw ValidationError("Choose different ports when the API and Open WebUI share a bind address.")
        }
        adminEmail = adminEmail.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !adminEmail.isEmpty else {
            throw ValidationError("Provide a nonempty --admin-email for Open WebUI.")
        }
    }

    // The same address is used for a socket bind, an HTTP destination and a
    // Docker publish argument. Never interpret URL or port syntax as a host.
    private static func bindAddress(_ value: String, option: String) throws -> String {
        let host = value.trimmingCharacters(in: .whitespacesAndNewlines)
        if host.lowercased() == "localhost" { return "127.0.0.1" }
        var ipv4 = in_addr()
        var ipv6 = in6_addr()
        if inet_pton(AF_INET, host, &ipv4) == 1 || inet_pton(AF_INET6, host, &ipv6) == 1 { return host }
        throw ValidationError("Use localhost or an IP address for \(option).")
    }

    var webuiAddress: String { webuiHost == "::1" ? "[::1]" : webuiHost }

    var serverHealthHost: String {
        switch host {
        case "0.0.0.0": "127.0.0.1"
        case "::": "[::1]"
        default: host.contains(":") ? "[\(host)]" : host
        }
    }

    // Only a paired launch can communicate a fresh key to both processes.
    // Reusing either service needs its existing key, as does an explicit LAN bind.
    func credentials(environment: [String: String] = ProcessInfo.processInfo.environment) throws -> OpenWebUICredentials {
        let apiKey = Self.normalized(apiKey) ?? Self.normalized(environment[APIServe.apiKeyEnvironmentKey])
        let password = adminPassword ?? environment[Self.adminPasswordEnvironmentKey]
        let needsLogin = !skipDocker || !skipConfigure
        if let apiKey {
            guard apiKey.lowercased() != "change-me", !apiKey.contains(";"),
                  apiKey.rangeOfCharacter(from: .controlCharacters) == nil else {
                throw ValidationError("Set MERERUN_API_KEY to a private, single-line key without semicolons.")
            }
        } else if skipServer || skipDocker || !APIServe.isLoopbackHost(host) {
            throw ValidationError("Set MERERUN_API_KEY when reusing a service or binding the API outside loopback.")
        }
        if needsLogin {
            // Check a trimmed copy, but the original spaces may be part of an existing password.
            guard let password, let trimmed = Self.normalized(password), trimmed.lowercased() != "admin",
                  password.rangeOfCharacter(from: .controlCharacters) == nil else {
                throw ValidationError("Set MERERUN_OPEN_WEBUI_ADMIN_PASSWORD to a private password for the Open WebUI account.")
            }
        }
        return OpenWebUICredentials(
            apiKey: apiKey ?? OpenWebUICredentials.newAPIKey(),
            adminPassword: needsLogin ? password : nil
        )
    }
}

struct OpenWebUICredentials {
    let apiKey: String
    let adminPassword: String?

    static func newAPIKey() -> String {
        var random = SystemRandomNumberGenerator()
        let bytes = (0..<32).map { _ in UInt8.random(in: .min ... .max, using: &random) }
        return Data(bytes).base64EncodedString()
    }

    // Docker's "-e NAME" form copies an environment variable by name. Keep
    // this list shared by the preview, process arguments and actual environment.
    static let dockerAPIKeyNames = [
        "OPENAI_API_KEY", "OPENAI_API_KEYS", "RAG_OPENAI_API_KEY",
        "IMAGES_OPENAI_API_KEY", "IMAGES_EDIT_OPENAI_API_KEY",
        "AUDIO_TTS_OPENAI_API_KEY", "AUDIO_STT_OPENAI_API_KEY"
    ]
    static let dockerPasswordName = "WEBUI_ADMIN_PASSWORD"

    static func childEnvironment(_ parent: [String: String] = ProcessInfo.processInfo.environment) -> [String: String] {
        var environment = parent
        let secrets = dockerAPIKeyNames + [
            dockerPasswordName, APIServe.apiKeyEnvironmentKey, OpenWebUIQuickstart.adminPasswordEnvironmentKey,
            "OPEN_WEBUI_AUTH_PASSWORD", "OPEN_WEBUI_TOKEN",
        ]
        for name in secrets {
            environment.removeValue(forKey: name)
        }
        return environment
    }

    func serverEnvironment(_ parent: [String: String] = ProcessInfo.processInfo.environment) -> [String: String] {
        var environment = Self.childEnvironment(parent)
        environment[APIServe.apiKeyEnvironmentKey] = apiKey
        return environment
    }

    func dockerEnvironment(_ parent: [String: String] = ProcessInfo.processInfo.environment) -> [String: String] {
        var environment = Self.childEnvironment(parent)
        for name in Self.dockerAPIKeyNames { environment[name] = apiKey }
        environment[Self.dockerPasswordName] = adminPassword
        return environment
    }
}

struct OpenWebUIServerConfig: Decodable {
    struct Features: Decodable {
        let auth: Bool
    }

    let features: Features

    func requireAuthentication() throws {
        guard features.auth else {
            throw ValidationError("Open WebUI has authentication disabled. Start an authenticated instance before configuring it.")
        }
    }
}

// A redirect can replay a sign-in or configuration body to another origin.
final class OpenWebUIHTTP: NSObject, URLSessionTaskDelegate, Sendable {
    static let session = URLSession(configuration: .ephemeral, delegate: OpenWebUIHTTP(), delegateQueue: nil)

    func urlSession(
        _ session: URLSession, task: URLSessionTask, willPerformHTTPRedirection response: HTTPURLResponse,
        newRequest request: URLRequest, completionHandler: @escaping @Sendable (URLRequest?) -> Void
    ) {
        completionHandler(nil)
    }
}
