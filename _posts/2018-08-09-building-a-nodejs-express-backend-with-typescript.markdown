---
title: "Building a NodeJS express backend with TypeScript"
layout: post
date: 2018-08-09 12:00
image: /assets/images/typescript-express-nodejs.jpg
headerImage: true
tag:
- markdown
- nodejs
- backend
- typescript
- expressjs
star: true
category: blog
author: alexolar
description: NodeJS backend with integrated Google Calendar, DOs and DON'Ts
---

# NodeJS + Express + TypeScript

Initially you'll need to execute some steps before you can actually start coding your own site. A backend application manipulates the data and executes commands by endpoint calling. This backend application will not be connected to a database. If you'd like to set up a DB connection in NodeJS I strongly recommend [TypeORM](https://github.com/typeorm/typeorm).

Let's start with initializing an `npm` project.

```bash
mkdir app-backend
cd app-backend
npm init
```

Just press `ENTER` a few times and you will be set to start. Now you should only have a `package.json` file in your folder. Moving on, let's install the most necessary packages first.

```bash
npm i --save typescript @types/node express @types/express ts-node
```

`ts-node` is not required, it just makes life easier by not having to transpile and run your code manually but using it in order to automate that. Create a src directory and initialize a config file for our TypeScript project.

```bash
mkdir src
npx tsc --init
```

`npx` is packaged with `npm` for us to be able to run packages without globally installing them our system. This can be useful in a lot of cases. The output of this operation should be a `tsconfig.json` file in which we implement some changes:

```json
{
  "compilerOptions": {
    "target": "es6",
    "module": "commonjs",
    "outDir": "./build",
    "rootDir": "./src",
    "strict": true,
    "esModuleInterop": true
  }
}
```

We added a `rootDir` and an `outDir` to our project as well as changing the transpilation target to `es6` instead of `es5`. Now we can start coding!

Create some files in the `src` directory such as `server.ts` `router.ts` and create the basic layers of a backend application excluding the repository since our app won't use any DB connection that we implement. Your file structure should look like this:

```bash
user@machine: ~/app-backend$ tree src/
src/
├── controllers
├── router.ts
├── server.ts
└── services

2 directories, 2 files
```

Since our app is going to integrate Google Calendar we need to create a service first that creates out token for verification. Without this token the application should not even start so it is a good strategy to start with this. Let's start coding! First of all create a `GoogleCalendarAuthService.ts` in the `services` folder.

```typescript
import * as fs from "fs";
import { OAuth2Client } from "google-auth-library";
import { google } from "googleapis";
import * as readline from "readline";
import * as util from "util";
import { SCOPE, TOKEN_PATH } from "../../config";

const readFile = util.promisify(fs.readFile);
const writeFile = util.promisify(fs.writeFile);

export class CalendarAuthService {

    public authorizedClient(): Promise<OAuth2Client> {
        return readFile("credentials.json").then((credentials) => {
            const { client_secret, client_id, redirect_uris } =
                JSON.parse(credentials.toString()).installed;
            const oAuth2Client = new google.auth.OAuth2(
                client_id, client_secret, redirect_uris[0]);
            return readFile(TOKEN_PATH).then((token) => {
                oAuth2Client.setCredentials(JSON.parse(token.toString()));
                return oAuth2Client;
            });
        }).catch((err) => {
            console.log("Authentication error:", err);
            throw err;
        });
    }

    public getAccessToken(client: OAuth2Client): void {
        const authUrl = client.generateAuthUrl({
            access_type: "offline",
            scope: SCOPE,
        });
        console.log("Authorize this app by visiting this url:", authUrl);
        const rl = readline.createInterface({
            input: process.stdin,
            output: process.stdout,
        });
        rl.question("Enter the code from that page here: ", (code) => {
            rl.close();
            const getToken = util.promisify(client.getToken);
            return getToken({code}).then((token) => {
                client.setCredentials(token);
                // Store the token to disk for later program executions
                writeFile(TOKEN_PATH, JSON.stringify(token)).then(() => {
                    console.log("Token stored to", TOKEN_PATH);
                    return client;
                });
            }).catch((err) => {
                return console.log("Token error: ", err);
            });
        });
    }

}
```