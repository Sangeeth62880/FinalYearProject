const http = require("http");
const config = require("./config.json");

const server = http.createServer((request, response) => {
  response.end(`Welcome to ${config.title}`);
});

server.listen(config.port);
