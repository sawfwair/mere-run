import StudioKit
import SwiftUI
import UniformTypeIdentifiers

/// Sheet for managing built-in and custom function tools linked to Chat ▸ Voice Router.
struct StudioVoiceToolsSheet: View {
    @ObservedObject var session: StudioVoiceRouterSession
    @Environment(\.dismiss) private var dismiss

    @State private var editingTool: StudioVoiceLinkedTool?
    @State private var isCreatingNewTool = false
    @State private var importMessage: String?

    var body: some View {
        VStack(spacing: 0) {
            header
            Divider()
            ScrollView {
                VStack(alignment: .leading, spacing: 18) {
                    modeSection
                    if let importMessage {
                        MereBanner(severity: .info, text: importMessage) {
                            self.importMessage = nil
                        }
                    }
                    toolsListSection
                }
                .padding(20)
            }
            Divider()
            footer
        }
        .frame(width: 680, height: 580)
        .background(MereRunTheme.background)
        .sheet(item: $editingTool) { tool in
            StudioVoiceToolEditorSheet(tool: tool) { saved in
                session.upsertTool(saved)
            }
        }
        .sheet(isPresented: $isCreatingNewTool) {
            StudioVoiceToolEditorSheet(
                tool: StudioVoiceLinkedTool(
                    name: "my_custom_tool",
                    description: "Describe when the voice assistant should call this tool.",
                    parametersJSON: """
                    {
                      "type": "object",
                      "properties": {
                        "query": {
                          "type": "string",
                          "description": "Primary input from the user."
                        }
                      },
                      "required": ["query"],
                      "additionalProperties": false
                    }
                    """,
                    isEnabled: true,
                    handler: .localWebhook,
                    webhookURL: "http://127.0.0.1:8787/tool"
                )
            ) { saved in
                session.upsertTool(saved)
            }
        }
    }

    private var header: some View {
        HStack {
            VStack(alignment: .leading, spacing: 3) {
                Text("Linked Voice Tools & Function Calling")
                    .font(MereRunTheme.sectionFont)
                Text("Tools are sent as OpenAI function schemas to mere.run speech route and executed locally when released.")
                    .font(MereRunTheme.captionFont)
                    .foregroundStyle(MereRunTheme.textSecondary)
            }
            Spacer()
            Button("Done") { dismiss() }
                .buttonStyle(.merePrimary)
                .controlSize(.small)
        }
        .padding(.horizontal, 20)
        .padding(.vertical, 14)
    }

    private var modeSection: some View {
        VStack(alignment: .leading, spacing: 8) {
            Text("Execution mode")
                .font(MereRunTheme.captionFont.weight(.semibold))
                .foregroundStyle(MereRunTheme.textSecondary)
            Picker("Execution mode", selection: $session.settings.toolMode) {
                ForEach(StudioVoiceToolMode.allCases, id: \.self) { mode in
                    Text(mode.title).tag(mode)
                }
            }
            .pickerStyle(.segmented)
            .labelsHidden()

            Text(modeExplanation)
                .font(MereRunTheme.captionFont)
                .foregroundStyle(MereRunTheme.textMuted)
        }
        .padding(14)
        .merePanel()
    }

    private var modeExplanation: String {
        switch session.settings.toolMode {
        case .safeConfirm:
            return "Safe Confirm stages proposed function calls in VoiceToolSession and asks before executing. "
                + "Saying “yes” releases the bound call with 0 extra LLM requests; speaking a change revises the draft."
        case .directAuto:
            return "Direct Auto-Execute passes tools with tool_choice=auto and runs released function calls immediately without a confirmation turn."
        case .off:
            return "Tools are disabled; turns route as pure spoken conversation with on-device SoundAnalysis acoustic cues."
        }
    }

    private var toolsListSection: some View {
        VStack(alignment: .leading, spacing: 10) {
            HStack {
                Text("Registered tools (\(session.settings.activeTools.count) active)")
                    .font(MereRunTheme.captionFont.weight(.semibold))
                    .foregroundStyle(MereRunTheme.textSecondary)
                Spacer()
                Button("Import JSON…", systemImage: "square.and.arrow.down") {
                    importToolsFromDisk()
                }
                .buttonStyle(.bordered)
                .controlSize(.small)

                Button("Add Custom Tool…", systemImage: "plus") {
                    isCreatingNewTool = true
                }
                .buttonStyle(.bordered)
                .controlSize(.small)
            }

            ForEach(session.settings.tools) { tool in
                toolRow(tool)
            }
        }
    }

    private func toolRow(_ tool: StudioVoiceLinkedTool) -> some View {
        HStack(alignment: .top, spacing: 12) {
            Toggle("", isOn: Binding(
                get: { tool.isEnabled },
                set: { _ in session.toggleTool(id: tool.id) }
            ))
            .toggleStyle(.checkbox)
            .labelsHidden()
            .padding(.top, 2)

            VStack(alignment: .leading, spacing: 4) {
                HStack(spacing: 8) {
                    Text(tool.name)
                        .font(.system(.callout, design: .monospaced).weight(.semibold))
                    Text(tool.handler.displayLabel)
                        .font(MereRunTheme.captionFont)
                        .foregroundStyle(MereRunTheme.accent)
                        .padding(.horizontal, 7)
                        .padding(.vertical, 2)
                        .background(MereRunTheme.accentSoft, in: Capsule())
                    if tool.toOpenAITool() == nil {
                        Text("Invalid JSON schema")
                            .font(MereRunTheme.captionFont)
                            .foregroundStyle(MereRunTheme.red)
                    }
                }
                Text(tool.description)
                    .font(.caption)
                    .foregroundStyle(MereRunTheme.textSecondary)
                if tool.handler == .localWebhook, let url = tool.webhookURL, !url.isEmpty {
                    Text("POST \(url)")
                        .font(.system(.caption2, design: .monospaced))
                        .foregroundStyle(MereRunTheme.textMuted)
                }
            }

            Spacer()

            HStack(spacing: 6) {
                Button("Edit") {
                    editingTool = tool
                }
                .buttonStyle(.bordered)
                .controlSize(.mini)

                if !tool.handler.isBuiltIn {
                    Button(role: .destructive) {
                        session.deleteTool(id: tool.id)
                    } label: {
                        Image(systemName: "trash")
                    }
                    .buttonStyle(.borderless)
                    .controlSize(.mini)
                    .help("Delete custom tool")
                }
            }
        }
        .padding(12)
        .merePanel()
    }

    private var footer: some View {
        HStack {
            Button("Restore Built-in Tools") {
                session.resetBuiltInTools()
            }
            .buttonStyle(.bordered)
            .controlSize(.small)
            Spacer()
            Text("Custom webhooks are restricted to localhost / 127.0.0.1.")
                .font(MereRunTheme.captionFont)
                .foregroundStyle(MereRunTheme.textMuted)
        }
        .padding(.horizontal, 20)
        .padding(.vertical, 12)
    }

    private func importToolsFromDisk() {
        guard let url = StudioFilePanels.chooseFile(
            title: "Import OpenAI Tools JSON",
            allowedContentTypes: [.json]
        ).first else { return }
        do {
            let count = try session.importOpenAITools(from: url)
            importMessage = "Imported \(count) tool(s) from \(url.lastPathComponent)."
        } catch {
            importMessage = "Could not import tools JSON: \(error.localizedDescription)"
        }
    }
}

/// Editor sheet for creating or modifying a linked Voice Router tool.
private struct StudioVoiceToolEditorSheet: View {
    @State private var draft: StudioVoiceLinkedTool
    let onSave: (StudioVoiceLinkedTool) -> Void
    @Environment(\.dismiss) private var dismiss

    init(tool: StudioVoiceLinkedTool, onSave: @escaping (StudioVoiceLinkedTool) -> Void) {
        _draft = State(initialValue: tool)
        self.onSave = onSave
    }

    private var isSchemaValid: Bool {
        draft.toOpenAITool() != nil
    }

    var body: some View {
        VStack(spacing: 0) {
            HStack {
                Text(draft.handler.isBuiltIn ? "Edit Built-in Tool" : "Configure Custom Voice Tool")
                    .font(MereRunTheme.sectionFont)
                Spacer()
                if !draft.handler.isBuiltIn {
                    Menu("Templates") {
                        Button("Smart Home Light (Webhook)") { applySmartHomeTemplate() }
                        Button("Order Coffee (Simulated)") { applyCoffeeOrderTemplate() }
                    }
                    .menuStyle(.borderlessButton)
                    .fixedSize()
                }
            }
            .padding(.horizontal, 20)
            .padding(.vertical, 14)

            Divider()

            ScrollView {
                VStack(alignment: .leading, spacing: 14) {
                    LabeledContent("Function name") {
                        TextField("snake_case_name", text: $draft.name)
                            .textFieldStyle(.roundedBorder)
                            .font(.system(.body, design: .monospaced))
                            .disabled(draft.handler.isBuiltIn)
                    }

                    LabeledContent("Description") {
                        TextField("What this tool does", text: $draft.description)
                            .textFieldStyle(.roundedBorder)
                    }

                    if !draft.handler.isBuiltIn {
                        LabeledContent("Execution") {
                            Picker("Execution", selection: $draft.handler) {
                                Text("Local HTTP Webhook").tag(StudioVoiceToolHandlerKind.localWebhook)
                                Text("Simulated (Inspector)").tag(StudioVoiceToolHandlerKind.simulated)
                            }
                            .pickerStyle(.segmented)
                            .labelsHidden()
                        }

                        if draft.handler == .localWebhook {
                            LabeledContent("Webhook URL") {
                                TextField("http://127.0.0.1:8787/tool", text: Binding(
                                    get: { draft.webhookURL ?? "" },
                                    set: { draft.webhookURL = $0 }
                                ))
                                .textFieldStyle(.roundedBorder)
                                .font(.system(.body, design: .monospaced))
                            }
                        }
                    }

                    VStack(alignment: .leading, spacing: 6) {
                        HStack {
                            Text("Parameters JSON Schema")
                                .font(MereRunTheme.captionFont.weight(.semibold))
                                .foregroundStyle(MereRunTheme.textSecondary)
                            Spacer()
                            Text(isSchemaValid ? "Valid JSON" : "Invalid JSON or empty name")
                                .font(MereRunTheme.captionFont)
                                .foregroundStyle(isSchemaValid ? MereRunTheme.green : MereRunTheme.red)
                        }
                        TextEditor(text: $draft.parametersJSON)
                            .font(.system(.callout, design: .monospaced))
                            .frame(minHeight: 180)
                            .padding(6)
                            .background(MereRunTheme.surface, in: RoundedRectangle(cornerRadius: 8))
                            .overlay(
                                RoundedRectangle(cornerRadius: 8)
                                    .stroke(MereRunTheme.border, lineWidth: 1)
                            )
                    }
                }
                .padding(20)
            }

            Divider()

            HStack {
                Button("Cancel") { dismiss() }
                    .buttonStyle(.bordered)
                Spacer()
                Button("Save Tool") {
                    onSave(draft)
                    dismiss()
                }
                .buttonStyle(.merePrimary)
                .disabled(!isSchemaValid)
            }
            .padding(.horizontal, 20)
            .padding(.vertical, 12)
        }
        .frame(width: 560, height: 480)
        .background(MereRunTheme.background)
    }

    private func applySmartHomeTemplate() {
        draft.name = "set_room_lights"
        draft.description = "Turn lights on or off or set brightness for a room."
        draft.handler = .localWebhook
        draft.webhookURL = "http://127.0.0.1:8787/lights"
        draft.parametersJSON = """
        {
          "type": "object",
          "properties": {
            "room": {"type": "string", "description": "Room name, e.g. kitchen or office."},
            "state": {"type": "string", "enum": ["on", "off"]},
            "brightness_percent": {"type": "integer", "minimum": 0, "maximum": 100}
          },
          "required": ["room", "state"],
          "additionalProperties": false
        }
        """
    }

    private func applyCoffeeOrderTemplate() {
        draft.name = "order_coffee"
        draft.description = "Place a coffee drink order once size, drink, and milk preference are known."
        draft.handler = .simulated
        draft.webhookURL = nil
        draft.parametersJSON = """
        {
          "type": "object",
          "properties": {
            "drink": {"type": "string", "enum": ["latte", "cappuccino", "americano", "cold_brew"]},
            "size": {"type": "string", "enum": ["small", "medium", "large"]},
            "milk": {"type": "string", "enum": ["whole", "oat", "almond", "none"]}
          },
          "required": ["drink", "size"],
          "additionalProperties": false
        }
        """
    }
}
