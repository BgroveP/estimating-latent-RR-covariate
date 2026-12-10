"""
    helloworld()

Prompt the user for their name and age, then print a greeting.
"""
function helloworld()
    print("Enter your name: ")
    name = readline()

    print("Enter your age: ")
    age = parse(Int, readline())

    println("Hello, $(name)! You are $(age) years old.")
    return nothing
end
