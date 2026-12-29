#include "cli.h"
#include <iostream>
using namespace hy;
int main() {
    try {
        Request r;
        r.temperature = 1;
        r.seed = 123;
        r.p = .95f;
        for (int k : {0, 1, 20}) {
            r.k = k;
            Sampler sequential(r), verified(r);
            std::vector<float> row(Vocab);
            for (int step = 0; step < 8; ++step) {
                for (int i = 0; i < Vocab; ++i)
                    row[i] = -float((i + Vocab - step) % Vocab) / 16;
                sequential.logits = row;
                int id = sequential.sample(r, step, sequential.logits.data());
                require(id == verified.sample(r, step, row.data()), "Target sampling changed RNG sequence");
                require(k != 1 || id == step, "Top-1 did not return the best candidate");
            }
        }
        auto request = [](const char *s) { return hy::parse(meta::parse(s), {}); };
        auto reject = [&](const char *s) {
            try {
                request(s);
            } catch (const std::exception &) {
                return;
            }
            throw std::runtime_error("Invalid request accepted");
        };
        request(R"({"prompt":"x","repetition_penalty":1,"frequency_penalty":0,"presence_penalty":0})");
        reject(R"({"prompt":"x","repetition_penalty":1.1})");
        reject(R"({"prompt":"x","frequency_penalty":1})");
        reject(R"({"prompt":"x","presence_penalty":-1})");
        auto a = request(R"({
      "messages":[{"role":"user","content":"weather"}],
      "tools":[{"type":"function","function":{"name":"get","parameters":{"type":"object","properties":{"days":{"type":"integer"},"city":{"type":"string"}}}}}],
      "tool_choice":{"type":"function","function":{"name":"get"}}})");
        auto calls = chat::decode(
            "<tool_calls:opensource><tool_call:opensource>get"
            "<arg_key:opensource>days</arg_key:opensource><arg_value:opensource>2</arg_value:opensource>"
            "<arg_key:opensource>city</arg_key:opensource><arg_value:opensource>\"NY\"</arg_value:opensource>"
            "</tool_call:opensource></tool_calls:opensource>",
            a.tools, "call");
        require(a.tools.required && calls.size() == 1 && calls[0].id == "call_0", "Missing forced call");
        auto full = meta::parse(R"({"role":"assistant")" + chat::toolField(calls) + "}");
        auto delta = meta::parse(calls[0].wire(0));
        auto &call = full["tool_calls"][0];
        require(chat::toolField({}).empty() && !call.HasMember("index") && meta::integer(delta["index"]) == 0 &&
                    call["function"] == delta["function"] && call["id"] == delta["id"],
                "Streamed and full tool calls differ");
        auto args = meta::parse(calls[0].args);
        require(meta::integer(args["days"]) == 2 && meta::text(args["city"]) == "\"NY\"", "Bad argument type");
        auto h = request(R"({"messages":[{"role":"user","content":"queries"},
        {"role":"assistant","tool_calls":[{"id":"1","function":{"name":"f","arguments":"{}"}},
        {"id":"2","function":{"name":"g","arguments":{}}}]},
        {"role":"tool","tool_call_id":"2","content":"second"},
        {"role":"tool","tool_call_id":"1","content":"first"}]})");
        auto &results = h.messages.back().parts[0];
        require(results.find("first") < results.find("second") && results.find("second") != string::npos,
                "Tool result order");
        reject(R"({"messages":[{"role":"user","content":"query"},{"role":"tool","content":"orphan"}]})");
        reject(R"({"prompt":"x","max_tokens":2,"max_completion_tokens":1})");
        reject(R"({"prompt":"x","enable_thinking":true,"chat_template_kwargs":{"reasoning_effort":"none"}})");
        reject(R"({"prompt":"x","stop":[""]})");
        reject(R"({"prompt":"x","logprobs":21})");
        auto m = request(
            R"({"messages":[{"role":"user","content":[{"type":"image_url","image_url":{"url":"data:image/png;base64,AA=="}},
       {"type":"text","text":"compare"},{"type":"image_url","image_url":{"url":"data:image/jpeg;base64,AA=="}}]}],"stop":["end"],"max_completion_tokens":4})");
        require(m.images.size() == 2 && m.messages[0].parts[1] == "compare" && m.stop[0] == "end" &&
                    m.maxTokens == 4,
                "Multi-image ordering");
        using G = chat::Grammar;
        auto schema = G::from(meta::parse(
            R"({"type":"object","properties":{"k":{"type":"array","items":{"type":"string","enum":["a","b"]}}},"required":["k"],"additionalProperties":false})"));
        require(schema.test(R"({"k":["a"]})") == G::Complete && schema.test(R"({"k":["a",)") == G::Prefix &&
                    schema.test(R"({"k":["z"]})") == G::Bad && schema.test("{}") == G::Bad &&
                    schema.test(R"({"k":[],"k":[]})") == G::Bad,
                "Schema constraints");
        reject(
            R"({"messages":[{"role":"user","content":"x"}],"response_format":{"type":"json_schema","json_schema":{"schema":{"type":"object","properties":{},"pattern":"."}}}})");
        return 0;
    } catch (const std::exception &e) {
        std::cerr << e.what() << "\n";
        return 1;
    }
}
