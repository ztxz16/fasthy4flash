#include "cli.h"
#include <fastllm_runtime/hub/fastllm_hub_v1.h>
#include <atomic>
#include <charconv>
#include <memory>
#include <thread>
#include <cctype>
#include <sys/socket.h>
#include <netinet/in.h>
#include <unistd.h>

namespace hy {
namespace {
struct Client {
    int fd;
    bool started = false;
    explicit Client(int socket) : fd(socket) {
        timeval timeout{15, 0};
        setsockopt(fd, SOL_SOCKET, SO_RCVTIMEO, &timeout, sizeof(timeout));
        setsockopt(fd, SOL_SOCKET, SO_SNDTIMEO, &timeout, sizeof(timeout));
    }
    Client(const Client &) = delete;
    ~Client() { close(fd); }
    void write(std::string_view s) {
        while (!s.empty()) {
            auto n = send(fd, s.data(), s.size(), MSG_NOSIGNAL);
            if (n <= 0)
                throw std::runtime_error("Client disconnected");
            s.remove_prefix(n);
        }
    }
    void reply(std::string_view body, string status = "200 OK") {
        started = true;
        write("HTTP/1.1 " + status +
              "\r\nContent-Type: application/json\r\nConnection: close\r\nContent-Length: " +
              std::to_string(body.size()) + "\r\n\r\n");
        write(body);
    }
    string read(string &body) {
        string data;
        auto more = [&] {
            char buf[8192];
            auto n = recv(fd, buf, sizeof(buf), 0);
            require(n > 0, "Truncated request");
            data.append(buf, n);
        };
        size_t end;
        while ((end = data.find("\r\n\r\n")) == string::npos) {
            require(data.size() < 32768, "Header too large");
            more();
        }
        size_t pos = data.find("\r\n");
        require(pos >= 9 && data.substr(pos - 9, 9) == " HTTP/1.1", "Expected HTTP/1.1");
        auto route = data.substr(0, pos - 9);
        size_t length = 0;
        bool supplied = false;
        while (pos < end) {
            auto next = data.find("\r\n", pos + 2);
            auto line = data.substr(pos + 2, next - pos - 2);
            pos = next;
            auto sep = line.find(':');
            require(sep != string::npos, "Malformed header");
            string key = line.substr(0, sep);
            for (auto &c : key)
                c = std::tolower(static_cast<unsigned char>(c));
            require(key != "transfer-encoding", "Use Content-Length");
            if (key != "content-length")
                continue;
            auto v = line.find_first_not_of(" \t", sep + 1);
            require(!supplied && v != string::npos, "Bad Content-Length");
            auto z = std::from_chars(line.data() + v, line.data() + line.size(), length);
            require(z.ec == std::errc() && z.ptr == line.data() + line.size() && length <= 4194304,
                    "Bad request length");
            supplied = true;
        }
        while (data.size() < end + 4 + length)
            more();
        body = data.substr(end + 4, length);
        return route;
    }
};
struct Server {
    Scheduler &scheduler;
    Tokenizer &tokenizer;
    const Options &options;
    std::string_view modelId;
    fhv1::Meter meter{};
    std::atomic<uint64_t> counter{0};
    void chat(Client &client, const string &body, bool plain = false) {
        auto doc = meta::parse(body);
        require(meta::text(meta::field(doc, "model")) == modelId, "Unknown model");
        require(doc.HasMember(plain ? "prompt" : "messages"), "Missing prompt or messages");
        require(!plain || (!doc.HasMember("tools") && !doc.HasMember("tool_choice")), "Tools require chat");
        require(!doc.HasMember("functions") && !doc.HasMember("function_call"), "Use tools and tool_choice");
        if (doc.HasMember("n"))
            require(meta::integer(doc["n"]) == 1, "Only one choice is supported");
        bool stream = false, usage = false;
        if (doc.HasMember("stream")) {
            require(doc["stream"].IsBool(), "Invalid stream flag");
            stream = doc["stream"].GetBool();
        }
        if (doc.HasMember("stream_options")) {
            auto &o = doc["stream_options"];
            require(o.IsObject(), "Invalid stream_options");
            if (o.HasMember("include_usage")) {
                require(o["include_usage"].IsBool(), "Invalid include_usage");
                usage = o["include_usage"].GetBool();
            }
        }
        auto request = parse(doc, Request{});
        if (plain) {
            require(!request.prompt.empty() && !request.think && !doc.HasMember("echo"),
                    "Expected a nonempty text prompt");
            request.raw = std::move(request.prompt);
        }
        fhv1::Run run(meter, options.batch);
        if (!run.pending) {
            client.reply(R"({"error":{"message":"Model busy"}})", "503 Service Unavailable");
            return;
        }
        auto sequence = ++counter;
        auto prefix = string("{\"id\":\"") + (plain ? "cmpl-" : "chatcmpl-") + std::to_string(sequence) +
                      "\",\"model\":" + json(modelId) + ",\"created\":" + std::to_string(std::time(nullptr)) +
                      ",\"object\":" +
                      json(plain    ? "text_completion"
                           : stream ? "chat.completion.chunk"
                                    : "chat.completion") +
                      ",\"choices\":";
        vector<Score> pendingScores;
        size_t offset = 0;
        auto chunk = [&](string data, string finish = "null") {
            if (!client.started) {
                client.started = true;
                client.write("HTTP/1.1 200 OK\r\nConnection: close\r\nCache-Control: no-cache\r\nContent-Type: "
                             "text/event-stream\r\n\r\n");
                if (!plain)
                    client.write(
                        "data: " + prefix +
                        "[{\"index\":0,\"delta\":{\"role\":\"assistant\"},\"finish_reason\":null}]}\n\n");
            }
            client.write("data: " + prefix + "[{\"index\":0," + (plain ? "\"text\":" : "\"delta\":") + data +
                         probabilities(tokenizer, pendingScores, plain, offset) +
                         ",\"finish_reason\":" + finish + "}]}\n\n");
        };
        string pending;
        auto emit = [&](std::string_view piece, bool thought, const Score *score) {
            run.timing.token();
            if (!stream)
                return;
            if (score)
                pendingScores.push_back(*score);
            pending += piece;
            size_t end = pending.size();
            while (end && ((unsigned char)pending[end - 1] & 192) == 128)
                --end;
            if (end) {
                auto c = (unsigned char)pending[end - 1];
                size_t len = c >= 240 ? 4 : c >= 224 ? 3 : c >= 192 ? 2 : 1;
                if (pending.size() - end + 1 < len)
                    return;
            }
            if (plain)
                chunk(json(pending));
            else
                chunk(string(thought ? "{\"reasoning_content\":" : "{\"content\":") + json(pending) + "}");
            pending.clear();
            pendingScores.clear();
        };
        auto out = generate(scheduler, tokenizer, options, request, emit);
        auto calls = out.toolCalls(request, sequence);
        auto finish = out.finishReason(calls);
        auto stats = "\"usage\":{\"prompt_tokens\":" + std::to_string(out.input) +
                     ",\"prompt_tokens_details\":{\"cached_tokens\":" + std::to_string(out.cached) + "}" +
                     ",\"completion_tokens\":" + std::to_string(out.ids.size()) +
                     ",\"total_tokens\":" + std::to_string(out.input + out.ids.size()) + "}";
        if (stream) {
            pendingScores.clear();
            for (size_t i = 0; i < calls.size(); ++i)
                chunk("{\"tool_calls\":[" + calls[i].wire(int(i)) + "]}");
            chunk(plain ? "\"\"" : "{}", finish);
            if (usage)
                client.write("data: " + prefix + "[]," + stats + "}\n\n");
            client.write("data: [DONE]\n\n");
        } else if (plain) {
            client.reply(prefix + "[{\"index\":0,\"text\":" + json(out.text) +
                         probabilities(tokenizer, out.scores, true, offset) + ",\"finish_reason\":" + finish +
                         "}]," + stats + "}");
        } else {
            client.reply(prefix + "[{\"index\":0,\"message\":{\"role\":\"assistant\",\"content\":" +
                         json(out.text) + ",\"reasoning_content\":" + json(out.thinking) +
                         chat::toolField(calls) + "}" + probabilities(tokenizer, out.scores, false, offset) +
                         ",\"finish_reason\":" + finish + "}]," + stats + "}");
        }
        run.finish(out.input, out.cached, out.ids.size());
    }
    void handle(int fd) {
        Client client(fd);
        try {
            string body;
            auto route = client.read(body);
            if (route == "GET /health")
                client.reply(R"({"status":"ok"})");
            else if (route == "GET /v1/models")
                client.reply("{\"object\":\"list\",\"data\":[{\"id\":" + json(modelId) +
                             ",\"object\":\"model\"}]}");
            else if (route == "GET /v1/capabilities" || route == "GET /metrics") {
                fhv1::Profile profile{"fasthy4flash", modelId,         options.context,
                                      options.batch,  options.history, true,
                                      false,          false,           options.dfly ? "dfly" : "none",
                                      options.vision};
                fhv1::Json snapshot;
                fhv1::Sample sample;
                if (route == "GET /metrics")
                    scheduler.snapshot(sample, options);
                client.reply(snapshot.render(profile, meter, route == "GET /v1/capabilities", sample));
            } else if (route == "POST /v1/chat/completions")
                chat(client, body);
            else if (route == "POST /v1/completions")
                chat(client, body, true);
            else
                client.reply(R"({"error":{"message":"Unknown route"}})", "404 Not Found");
        } catch (std::exception &e) {
            if (!client.started)
                try {
                    client.reply("{\"error\":{\"message\":" + json(e.what()) + "}}", "400 Bad Request");
                } catch (...) {
                }
        }
    }
};
} // namespace
void serve(Engine &engine, Tokenizer &tokenizer, const Options &options, int port, std::string_view modelId) {
    int fd = socket(AF_INET, SOCK_STREAM | SOCK_CLOEXEC, 0);
    require(fd >= 0, "socket failed");
    int one = 1;
    setsockopt(fd, SOL_SOCKET, SO_REUSEADDR, &one, sizeof(one));
    sockaddr_in addr{};
    addr.sin_family = AF_INET;
    addr.sin_port = htons(port);
    addr.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
    require(!bind(fd, reinterpret_cast<sockaddr *>(&addr), sizeof(addr)) && !listen(fd, 16),
            "Cannot listen on requested port");
    Scheduler scheduler(engine, options.batch);
    Server server{scheduler, tokenizer, options, modelId};
    std::fprintf(stderr, "API http://127.0.0.1:%d\n", port);
    auto worker = [&] {
        for (;;) {
            int client = accept4(fd, nullptr, nullptr, SOCK_CLOEXEC);
            if (client >= 0)
                server.handle(client);
            else if (errno != EINTR)
                std::this_thread::sleep_for(std::chrono::milliseconds(50));
        }
    };
    vector<std::thread> workers;
    for (int i = 0; i < options.batch + 1; ++i)
        workers.emplace_back(worker);
    worker();
    for (auto &t : workers)
        t.join();
}
} // namespace hy
