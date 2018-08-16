---
title: "Building a Spring Boot application using Java"
layout: post
date: 2018-08-19 12:00
image: /assets/images/book-stack.png
headerImage: true
tag:
- backend
- java
- spring
- rest
star: true
category: blog
author: alexolar
description: Basics of building a Spring Boot application with Gradle
---

# Spring

<p>Using Gradle it is pretty easy to start a new project. I am using `Gradle 4.9` and `Java 10` by default and `IntellIJ IDEA` for editing. I am using the command line to run basic commands for initialization.</p>

```bash
gradle init --type java-application
```

<p>This creates the following tree structure:</p>

```bash
.
|-- build.gradle
|-- gradle
|   `-- wrapper
|       |-- gradle-wrapper.jar
|       `-- gradle-wrapper.properties
|-- gradlew
|-- gradlew.bat
|-- settings.gradle
`-- src
    |-- main
    |   `-- java
    |       `-- App.java
    `-- test
        `-- java
            `-- AppTest.java

7 directories, 8 files
```

<p>Let's update the project name in `settings.gradle` and the `build.gradle` file should be modified as well to suit our needs properly.</p>

```java
/*
* build.gradle file
*/

buildscript {
    repositories {
        mavenCentral()
    }
    dependencies {
        classpath("org.springframework.boot:spring-boot-gradle-plugin:2.0.3.RELEASE")
    }
}

plugins {
    id 'java'
    id 'application'
}

apply plugin: 'org.springframework.boot'
apply plugin: 'io.spring.dependency-management'

bootJar{
    baseName = projects.name
    version = '0.1.0'
}

dependencies {
    compile 'com.google.guava:guava:23.0'
    compile("org.springframework.boot:spring-boot-starter-web")
    testCompile 'junit:junit:4.12'
}

repositories {
    mavenCentral()
    jcenter()
}
```

```java
/*
* settings.gradle file
*/

rootProject.name = 'spring-boot-basic'
```

<p>The Spring framework provides support for creating a lot of Java files that enables the developer to focus on building the business logic instead of creating boiler plate code. With annotations on simple POJOs one can acquire a much more flexible and way more elaborate code.</p>

<p>Moving on to the `App.java` file we should set up a `@SpringBootApplication`. This annotation provides support to set up a `Tomcat` server running on port `8080` by default. In order to be able to run the application we should create an `app` package inside `src/main/java` because otherwise the framwork fails to detect our app.</p>

```java
/*
* App.java file
*/

package app;

import org.springframework.boot.SpringApplication;
import org.springframework.boot.autoconfigure.SpringBootApplication;

@SpringBootApplication
public class App {

    public static void main(String[] args) {
        SpringApplication.run(App.class, args);
    }

}
```

<p>Let's move on with defineing endpoint for serving static `html` content from a folder with `css` and `js` files. For this, I downloaded a project from a public site hosting basic templates [here](https://www.html5webtemplates.co.uk/downloads/Elements.zip). Copying the content inside the `src/main/resources/webpage` folder of our apllication we can easilly serve static content with our Spring App. Folder structure should look like this after setting up an `application.yml` file as well with the following properties:</p>

```bash
|-- build.gradle
|-- gradle
|   `-- wrapper
|       |-- gradle-wrapper.jar
|       `-- gradle-wrapper.properties
|-- gradlew
|-- gradlew.bat
|-- settings.gradle
`-- src
    |-- main
    |   |-- java
    |   |   `-- app
    |   |       |-- App.java
    |   |       |-- controllers
    |   |       `-- services
    |   `-- resources
    |       `-- webpage
    |       `-- application.yml
    `-- test
        `-- java
            `-- app
```

```yml

```