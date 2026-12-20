import XCTest
@testable import AudioSTT
@testable import AudioTTS
@testable import MereRunCLI
@testable import MereRunCore

final class OpenWebUICommandTests: XCTestCase {
    func testOpenWebUICommandExposesQuickstart() {
        let commandNames = Set(OpenWebUI.configuration.subcommands.map { $0.configuration.commandName })

        XCTAssertEqual(commandNames, Set(["quickstart"]))
    }

    func testQuickstartParsesDefaults() throws {
        let command = try OpenWebUIQuickstart.parse([])

        XCTAssertEqual(command.host, "127.0.0.1")
        XCTAssertEqual(command.port, 8080)
        XCTAssertNil(command.engine)
        XCTAssertEqual(command.webuiHost, "127.0.0.1")
        XCTAssertEqual(command.webuiPort, 3000)
        XCTAssertEqual(command.containerName, "open-webui-mere-run")
        XCTAssertEqual(command.volumeName, "open-webui-mere-run-auth")
        XCTAssertEqual(command.adminEmail, "admin@example.com")
        XCTAssertEqual(command.image, "ghcr.io/open-webui/open-webui:main")
        XCTAssertNil(command.apiKey)
        XCTAssertEqual(command.textModel, Gemma4Resources.twelveBModelId)
        XCTAssertEqual(command.visionModel, Gemma4Resources.visionTwelveBModelId)
        XCTAssertEqual(command.embeddingModel, Qwen3EmbeddingCatalog.modelId)
        XCTAssertEqual(command.imageModel, ModelResolver.ModelID.zetaNano.rawValue)
        XCTAssertEqual(command.ttsModel, Qwen3TTSResources.defaultModelId)
        XCTAssertEqual(command.sttModel, ParakeetResources.defaultModelId)
        XCTAssertEqual(command.ttsFormat, "wav")
        XCTAssertNil(command.adminPassword)
        XCTAssertFalse(command.pull)
        XCTAssertFalse(command.acceptModelLicense)
        XCTAssertFalse(command.skipServer)
        XCTAssertFalse(command.skipDocker)
        XCTAssertFalse(command.skipConfigure)
        XCTAssertFalse(command.reset)
        XCTAssertFalse(command.dryRun)
    }

    func testQuickstartParsesOverrides() throws {
        let command = try OpenWebUIQuickstart.parse([
            "--host", "127.0.0.1",
            "--port", "11434",
            "--engine", "text-chat-lfm2",
            "--webui-host", "::1",
            "--webui-port", "3001",
            "--container-name", "owui-test",
            "--volume-name", "owui-volume",
            "--image", "ghcr.io/open-webui/open-webui:latest",
            "--api-key", "secret",
            "--text-model", LFM2Resources.defaultModelId,
            "--vision-model", Gemma4Resources.visionTwelveBModelId,
            "--embedding-model", Qwen3EmbeddingCatalog.modelId,
            "--image-model", "image-zimage-base",
            "--tts-model", "speech-tts-qwen3-customvoice",
            "--stt-model", "speech-asr-qwen3",
            "--tts-format", "mp3",
            "--admin-email", "owner@example.test",
            "--admin-password", "password",
            "--wait-seconds", "30",
            "--pull",
            "--accept-model-license",
            "--skip-server",
            "--skip-docker",
            "--skip-configure",
            "--reset",
            "--dry-run",
            "--quiet",
        ])

        XCTAssertEqual(command.host, "127.0.0.1")
        XCTAssertEqual(command.port, 11_434)
        XCTAssertEqual(command.engine, .textChatLFM2)
        XCTAssertEqual(command.webuiHost, "::1")
        XCTAssertEqual(command.webuiPort, 3001)
        XCTAssertEqual(command.containerName, "owui-test")
        XCTAssertEqual(command.volumeName, "owui-volume")
        XCTAssertEqual(command.image, "ghcr.io/open-webui/open-webui:latest")
        XCTAssertEqual(command.apiKey, "secret")
        XCTAssertEqual(command.textModel, LFM2Resources.defaultModelId)
        XCTAssertEqual(command.imageModel, "image-zimage-base")
        XCTAssertEqual(command.ttsModel, "speech-tts-qwen3-customvoice")
        XCTAssertEqual(command.sttModel, "speech-asr-qwen3")
        XCTAssertEqual(command.ttsFormat, "mp3")
        XCTAssertEqual(command.adminEmail, "owner@example.test")
        XCTAssertEqual(command.adminPassword, "password")
        XCTAssertEqual(command.waitSeconds, 30)
        XCTAssertTrue(command.pull)
        XCTAssertTrue(command.acceptModelLicense)
        XCTAssertTrue(command.skipServer)
        XCTAssertTrue(command.skipDocker)
        XCTAssertTrue(command.skipConfigure)
        XCTAssertTrue(command.reset)
        XCTAssertTrue(command.dryRun)
        XCTAssertTrue(command.quiet)
    }

    func testQuickstartDefaultPublicImagePullNeedsNoTermsAcknowledgement() throws {
        let modelsRoot = FileManager.default.temporaryDirectory
            .appendingPathComponent("mere-run-open-webui-terms-\(UUID().uuidString)", isDirectory: true)
        defer {
            MereRunModelPaths.setProcessModelsDirOverride(nil)
            try? FileManager.default.removeItem(at: modelsRoot)
        }
        MereRunModelPaths.setProcessModelsDirOverride(modelsRoot)

        let publicPull = try OpenWebUIQuickstart.parse(["--pull"])
        XCTAssertNil(publicPull.unacknowledgedUsageTermsMessage())

        let accepted = try OpenWebUIQuickstart.parse(["--pull", "--accept-model-license"])
        XCTAssertNil(accepted.unacknowledgedUsageTermsMessage())
    }

    func testPreviewCannotSerializeCredentials() throws {
        let command = try OpenWebUIQuickstart.parse([
            "--dry-run", "--api-key", "sentinel-key-'$1", "--admin-password", "sentinel-password"
        ])
        let plan = try command.makePlan().render()
        XCTAssertFalse(plan.contains("sentinel-"))
        XCTAssertFalse(plan.contains("--api-key"))
        XCTAssertFalse(plan.contains("--admin-password"))
        XCTAssertTrue(plan.contains("MERERUN_API_KEY"))
        XCTAssertTrue(plan.contains("MERERUN_OPEN_WEBUI_ADMIN_PASSWORD"))
        XCTAssertTrue(plan.contains("api serve --engine text-chat-gemma4"))
        XCTAssertTrue(plan.contains("--model text-chat-gemma4-12b"))
        XCTAssertTrue(plan.contains("(\nexport OPENAI_API_KEY=\"${MERERUN_API_KEY:?}\""))
        XCTAssertTrue(plan.contains("OPENAI_API_BASE_URL=http://host.docker.internal:8080/v1"))
        XCTAssertTrue(plan.contains("RAG_EMBEDDING_MODEL=text-embed-qwen3-0.6b"))
        XCTAssertTrue(plan.contains("ENABLE_IMAGE_EDIT=False"))
        XCTAssertTrue(plan.contains("AUDIO_TTS_OPENAI_PARAMS={\"response_format\":\"wav\"}"))
        XCTAssertTrue(plan.contains("open-webui quickstart --skip-server --skip-docker"))
        XCTAssertTrue(plan.contains("--vision-model vision-chat-gemma4-12b"))

        let reuse = try OpenWebUIQuickstart.parse(["--dry-run", "--skip-server", "--skip-docker"])
        let reusePlan = try reuse.makePlan().render()
        XCTAssertFalse(reusePlan.contains("api serve"))
        XCTAssertFalse(reusePlan.contains("docker run"))
    }

    func testNewLoopbackPairSharesAFreshKeyAcrossProviders() throws {
        let command = try OpenWebUIQuickstart.parse([])
        let environment = ["MERERUN_OPEN_WEBUI_ADMIN_PASSWORD": "only-for-this-test"]
        let first = try command.credentials(environment: environment)
        let second = try command.credentials(environment: environment)
        XCTAssertNotEqual(first.apiKey, second.apiKey)
        XCTAssertEqual(Data(base64Encoded: first.apiKey)?.count, 32)
        XCTAssertEqual(first.serverEnvironment([:])["MERERUN_API_KEY"], first.apiKey)
        for name in OpenWebUICredentials.dockerAPIKeyNames {
            XCTAssertEqual(first.dockerEnvironment([:])[name], first.apiKey)
        }
    }

    func testDockerLaunchRequiresAuthenticationWithoutPuttingSecretsInArguments() throws {
        let command = try OpenWebUIQuickstart.parse([
            "--admin-email", "owner@example.test", "--admin-password", "sentinel-password", "--api-key", "sentinel-api"
        ])
        let environment = [
            "MERERUN_API_KEY": "env-key", "MERERUN_OPEN_WEBUI_ADMIN_PASSWORD": "env-password",
            "WEBUI_ADMIN_PASSWORD": "stale-password", "OPENAI_API_KEY": "stale-key", "PATH": "/usr/bin",
            "OPEN_WEBUI_AUTH_PASSWORD": "legacy-password", "OPEN_WEBUI_TOKEN": "legacy-token"
        ]
        let credentials = try command.credentials(environment: environment)
        let server = credentials.serverEnvironment(environment)
        let docker = credentials.dockerEnvironment(environment)
        XCTAssertEqual(server, ["PATH": "/usr/bin", "MERERUN_API_KEY": "sentinel-api"])
        XCTAssertEqual(OpenWebUICredentials.childEnvironment(environment), ["PATH": "/usr/bin"])
        XCTAssertEqual(docker["WEBUI_ADMIN_PASSWORD"], "sentinel-password")
        XCTAssertNil(docker["MERERUN_OPEN_WEBUI_ADMIN_PASSWORD"])
        XCTAssertNil(docker["MERERUN_API_KEY"])
        let apiArgs = command.apiServeArguments(engine: .textChatGemma4)
        XCTAssertFalse(apiArgs.joined().contains("sentinel-"))
        XCTAssertFalse(apiArgs.contains("--api-key"))
        let args = command.dockerRunArguments()
        XCTAssertFalse(args.joined().contains("sentinel-"))
        XCTAssertTrue(args.contains("127.0.0.1:3000:8080"))
        XCTAssertTrue(args.contains("WEBUI_AUTH=True"))
        XCTAssertTrue(args.contains("ENABLE_SIGNUP=False"))
        XCTAssertTrue(args.contains("WEBUI_ADMIN_EMAIL=owner@example.test"))
        for name in OpenWebUICredentials.dockerAPIKeyNames + ["WEBUI_ADMIN_PASSWORD"] {
            let index = try XCTUnwrap(args.firstIndex(of: name))
            XCTAssertEqual(args[index - 1], "-e")
            XCTAssertFalse(args.contains { $0.hasPrefix(name + "=") })
            XCTAssertEqual(docker[name], name == "WEBUI_ADMIN_PASSWORD" ? "sentinel-password" : "sentinel-api")
        }
        #if os(macOS)
        XCTAssertFalse(args.contains { $0.hasPrefix("--add-host") })
        #endif
    }

    func testExplicitAndEnvironmentCredentialsHaveNoPredictableFallbacks() throws {
        let environment = ["MERERUN_API_KEY": " env-key ", "MERERUN_OPEN_WEBUI_ADMIN_PASSWORD": " env-password "]
        let command = try OpenWebUIQuickstart.parse(["--host", "0.0.0.0"])
        let credentials = try command.credentials(environment: environment)
        XCTAssertEqual(credentials.apiKey, "env-key")
        XCTAssertEqual(credentials.adminPassword, " env-password ")
        let explicit = try OpenWebUIQuickstart.parse(["--admin-password", " supplied password "])
        XCTAssertEqual(try explicit.credentials(environment: environment).adminPassword, " supplied password ")
        for badKey in ["", " ", "change-me", " CHANGE-ME ", "key\nheader", "one;two"] {
            var invalid = environment
            invalid["MERERUN_API_KEY"] = badKey
            XCTAssertThrowsError(try command.credentials(environment: invalid))
        }
        for badPassword in ["", " ", "admin", " Admin ", "pass\nword"] {
            var invalid = environment
            invalid["MERERUN_OPEN_WEBUI_ADMIN_PASSWORD"] = badPassword
            XCTAssertThrowsError(try command.credentials(environment: invalid))
        }
        let legacy = try OpenWebUIQuickstart.parse(["--api-key", "change-me"])
        XCTAssertThrowsError(try legacy.credentials(environment: environment))
        for value in ["admin", "", " ", "control\n"] {
            let invalid = try OpenWebUIQuickstart.parse(["--admin-password", value])
            XCTAssertThrowsError(try invalid.credentials(environment: environment))
        }
    }

    func testRequireCredentialsBeforeSideEffectsAndWhenReusingServices() throws {
        let password = ["MERERUN_OPEN_WEBUI_ADMIN_PASSWORD": "an-admin-password"]
        let key = ["MERERUN_API_KEY": "an-api-key"]
        for args in [["--skip-server"], ["--skip-docker"], ["--host", "0.0.0.0"], ["--host", "::"]] {
            let command = try OpenWebUIQuickstart.parse(args)
            XCTAssertThrowsError(try command.credentials(environment: password))
        }
        for args in [[], ["--skip-configure"], ["--skip-docker"], ["--reset", "--pull"]] {
            let command = try OpenWebUIQuickstart.parse(args)
            XCTAssertThrowsError(try command.credentials(environment: key))
        }
        let noLogin = try OpenWebUIQuickstart.parse(["--skip-docker", "--skip-configure"])
        XCTAssertNil(try noLogin.credentials(environment: key).adminPassword)
    }

    func testLoopbackBindingIsValidatedBeforeProducingAPlan() throws {
        for args in [
            ["--webui-host", "0.0.0.0"], ["--webui-host", "::"], ["--webui-host", "192.0.2.1"],
            ["--webui-host", "localhost:3002"], ["--host", "127.0.0.1@other.example"],
            ["--port", "0"], ["--webui-port", "65536"], ["--port", "3000"], ["--admin-email", " "]
        ] {
            XCTAssertThrowsError(try OpenWebUIQuickstart.parse(args))
        }
        let local = try OpenWebUIQuickstart.parse(["--webui-host", "localhost"])
        XCTAssertTrue(local.dockerRunArguments().contains("127.0.0.1:3000:8080"))
        let ipv6 = try OpenWebUIQuickstart.parse(["--host", "::1", "--webui-host", "::1"])
        XCTAssertEqual(ipv6.serverHealthHost, "[::1]")
        XCTAssertTrue(ipv6.dockerRunArguments().contains("[::1]:3000:8080"))
        let lan = try OpenWebUIQuickstart.parse(["--host", "2001:db8::1", "--port", "3000"])
        XCTAssertEqual(lan.serverHealthHost, "[2001:db8::1]")
        XCTAssertThrowsError(try lan.credentials(environment: ["MERERUN_OPEN_WEBUI_ADMIN_PASSWORD": "test-password"]))
    }

    func testExistingUnauthenticatedWebUIIsRefused() throws {
        func check(_ body: String) throws {
            let config = try JSONDecoder().decode(OpenWebUIServerConfig.self, from: Data(body.utf8))
            try config.requireAuthentication()
        }
        XCTAssertNoThrow(try check(#"{"features":{"auth":true}}"#))
        XCTAssertThrowsError(try check(#"{"features":{"auth":false}}"#))
        XCTAssertThrowsError(try check(#"{"features":{}}"#))
    }
}
